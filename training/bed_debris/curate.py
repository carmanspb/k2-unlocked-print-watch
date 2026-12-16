"""Build a small, manually reviewed obstruction-alarm starter set."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def frame_number(image: str) -> int:
    return int(Path(image).stem.rsplit("-", 1)[1])


def alarm_label(row: dict, rules: dict) -> int | None:
    if not row["usable"] or row["human_present"] or row.get("lighting") == "off":
        return None
    if row["kind"] == "empty":
        return 0
    if row["split"] == "validation" and row["source_label"] == "debris_visible":
        return 1
    visible = rules.get(row["split"], {})
    first = visible.get(row["run"], {}).get(row["sweep"])
    return 1 if first is not None and frame_number(row["image"]) >= first else None


def curate(index: list[dict], rules: dict) -> list[dict]:
    output = []
    for row in index:
        if row["split"] not in {"train", "validation"}:
            continue
        label = alarm_label(row, rules)
        if label is None:
            continue
        output.append({
            "image": row["image"],
            "label": label,
            "split": row["split"],
            "run": row["run"],
            "physical_plate_id": row["physical_plate_id"],
            "lighting": row["lighting"],
        })
    counts = Counter((row["split"], row["label"]) for row in output)
    for split in ("train", "validation"):
        for label in (0, 1):
            if counts[(split, label)] == 0:
                raise ValueError(f"No samples for {split} label {label}")
    by_run = defaultdict(set)
    for row in output:
        by_run[row["run"]].add(row["split"])
    if any(len(splits) > 1 for splits in by_run.values()):
        raise ValueError("A run crosses train and validation")
    return sorted(output, key=lambda row: (row["split"], row["image"]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--rules", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.index.read_text().splitlines()]
    rules = json.loads(args.rules.read_text())
    selected = curate(rows, rules)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(row) + "\n" for row in selected))
    print("Curated starter labels:", dict(Counter((r["split"], r["label"]) for r in selected)))


if __name__ == "__main__":
    main()
