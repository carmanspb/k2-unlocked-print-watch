"""Move complete capture runs between splits for a new dataset comparison."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from training.bed_debris.archive_utils import read_jsonl


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def resplit(labels: Path, index: Path, runs: Path, smoke: Path,
            split_map: Path, output_dir: Path) -> None:
    mapping = json.loads(split_map.read_text())
    index_rows = read_jsonl(index)
    old_splits = {(row["kind"], row["run"]): row["split"] for row in index_rows}
    for key, target in mapping.items():
        kind, run = key.split("/", 1)
        if (kind, run) not in old_splits or target not in {"train", "validation", "test"}:
            raise ValueError(f"Invalid run mapping: {key} -> {target}")
    def target(row: dict) -> str:
        return mapping.get(f'{row["kind"]}/{row["run"]}', row["split"])

    by_image = {row["image"]: row for row in index_rows}
    new_index = [{**row, "split": target(row)} for row in index_rows]
    new_runs = [{**row, "split": target(row)} for row in read_jsonl(runs)]
    new_labels = []
    labeled = set()
    for row in read_jsonl(labels):
        source = by_image[row["image"]]
        new_split = target(source)
        if new_split in {"train", "validation"}:
            new_labels.append({**row, "split": new_split,
                               "physical_plate_id": source["physical_plate_id"]})
            labeled.add(row["image"])
    for row in index_rows:
        if (row["kind"] == "empty" and row["usable"] and
                row["image"] not in labeled and
                target(row) in {"train", "validation"}):
            new_labels.append({"image": row["image"], "label": 0,
                               "split": target(row), "run": row["run"],
                               "physical_plate_id": row["physical_plate_id"],
                               "lighting": row["lighting"]})
    new_smoke = [row for row in read_jsonl(smoke)
                 if target(by_image[row["image"]]) == "test"]
    test_clear = [row for row in new_index if row["kind"] == "empty" and
                  row["split"] == "test" and row["usable"] and
                  row["sweep"] == "up-upper"]
    if test_clear and not any(row["expected_alarm"] is False for row in new_smoke):
        step = max(1, len(test_clear) // 8)
        new_smoke.extend({"image": row["image"], "expected_alarm": False}
                         for row in test_clear[::step][:8])
    output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(output_dir / "labels.jsonl", sorted(new_labels, key=lambda r: r["image"]))
    write_jsonl(output_dir / "images.jsonl", new_index)
    write_jsonl(output_dir / "runs.jsonl", new_runs)
    write_jsonl(output_dir / "alarm-smoke-test.jsonl", new_smoke)
    print(f"{len(new_labels)} labels; {len(new_smoke)} smoke-test frames")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("labels", "index", "runs", "smoke", "split-map", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    resplit(args.labels, args.index, args.runs, args.smoke,
            args.split_map, args.output_dir)


if __name__ == "__main__":
    main()
