"""Give rising-bed sweeps continuous frame numbers and a per-folder breakdown."""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

from training.bed_debris.stage_hf_dataset import digest, verify


FRAME = re.compile(r"up-(lower|upper)-(\d+)\.jpg$")


def number_sweeps(dataset: Path, mapping_output: Path) -> None:
    verify(dataset)
    labels = [json.loads(line) for line in (dataset / "labels.jsonl").read_text().splitlines()]
    provenance = [json.loads(line) for line in (dataset / "provenance.jsonl").read_text().splitlines()]
    groups: dict[tuple[str, str, str], set[str]] = defaultdict(set)
    for row in labels:
        source = Path(row["source_image"])
        if len(source.parts) < 3 or FRAME.fullmatch(source.name) is None:
            raise ValueError(f"Unexpected source frame: {source}")
        key = tuple(source.parts[:-1])
        groups[key].add(source.name)

    frame_names = {}
    for group, names in groups.items():
        def order(name: str) -> tuple[int, int]:
            match = FRAME.fullmatch(name)
            assert match is not None
            return (0 if match[1] == "lower" else 1, int(match[2]))
        for number, name in enumerate(sorted(names, key=order), 1):
            frame_names[(*group, name)] = f"frame-{number:04d}.jpg"

    def updated(row: dict) -> dict:
        row = dict(row)
        source = Path(row["source_image"])
        new_name = frame_names[(*source.parts[:-1], source.name)]
        row["source_image"] = str(source.with_name(new_name))
        row["image"] = str(Path(row["image"]).with_name(new_name))
        return row

    new_labels = [updated(row) for row in labels]
    new_provenance = [updated(row) for row in provenance]
    moves = [(dataset / "images" / old["image"], dataset / "images" / new["image"])
             for old, new in zip(labels, new_labels)]
    if len({str(target) for _, target in moves}) != len(moves):
        raise ValueError("Numbering would collide image paths")
    for source, target in moves:
        if not source.is_file() or (source != target and target.exists()):
            raise ValueError(f"Missing source or occupied target: {source} -> {target}")

    mapping_output.parent.mkdir(parents=True, exist_ok=True)
    with mapping_output.open("w") as stream:
        for old, new in zip(labels, new_labels):
            stream.write(json.dumps({"old_image": old["image"], "new_image": new["image"]}) + "\n")
    for source, target in moves:
        if source != target:
            source.rename(target)
    for filename, rows in (("labels.jsonl", new_labels),
                           ("provenance.jsonl", new_provenance)):
        (dataset / filename).write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))

    folders: dict[str, list[dict]] = defaultdict(list)
    for row in new_labels:
        folders[str(Path(row["image"]).parent)].append(row)
    breakdown_hashes = {}
    for relative, rows in sorted(folders.items()):
        rows.sort(key=lambda row: Path(row["image"]).name)
        positives = [row for row in rows if int(row["label"]) == 1]
        first = Path(positives[0]["image"]).name if positives else None
        breakdown = {
            "plate_id": rows[0]["physical_plate_id"],
            "plate_name": rows[0]["physical_plate_name"],
            "capture_group": Path(relative).parts[1],
            "run": rows[0]["run"],
            "recipe": rows[0]["recipe"],
            "frame_count": len(rows),
            "first_appearance": first,
            "first_appearance_basis": "earliest included frame with reviewed positive label",
            "note": "Excluded frames are not represented. For multiple objects, this marks the first visible obstruction, not each object's arrival.",
            "frames": [{"frame": Path(row["image"]).name, "label": int(row["label"]),
                        "first_appearance": Path(row["image"]).name == first}
                       for row in rows],
        }
        path = dataset / "images" / relative / "breakdown.json"
        path.write_text(json.dumps(breakdown, indent=2) + "\n")
        breakdown_hashes[str(Path("images") / relative / "breakdown.json")] = digest(path)
    manifest_path = dataset / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["labels_sha256"] = digest(dataset / "labels.jsonl")
    manifest["provenance_sha256"] = digest(dataset / "provenance.jsonl")
    manifest["breakdowns_sha256"] = breakdown_hashes
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    verify(dataset)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--mapping-output", type=Path, required=True,
                        help="Private old-to-new frame map outside the dataset")
    args = parser.parse_args()
    number_sweeps(args.dataset, args.mapping_output)


if __name__ == "__main__":
    main()
