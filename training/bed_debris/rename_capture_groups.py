"""Rename capture-group folders in a staged dataset and update image paths."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from training.bed_debris.stage_hf_dataset import digest, verify


def rename_groups(dataset: Path, names: dict[str, str]) -> None:
    verify(dataset)
    for old, new in names.items():
        if not old or not new or "/" in old or "/" in new or old == new:
            raise ValueError(f"Invalid capture-group rename: {old!r} -> {new!r}")
    if len(set(names.values())) != len(names):
        raise ValueError("Capture-group names must be unique")
    labels = [json.loads(line) for line in (dataset / "labels.jsonl").read_text().splitlines()]
    provenance = [json.loads(line) for line in (dataset / "provenance.jsonl").read_text().splitlines()]

    def update(row: dict) -> dict:
        row = dict(row)
        for key in ("image", "source_image"):
            if key not in row:
                continue
            parts = row[key].split("/")
            index = 1 if key == "image" else 0
            if len(parts) <= index or parts[index] not in names:
                raise ValueError(f"Unexpected capture group in {key}: {row[key]}")
            parts[index] = names[parts[index]]
            row[key] = "/".join(parts)
        return row

    revised_labels = [update(row) for row in labels]
    revised_provenance = [update(row) for row in provenance]
    if len({row["image"] for row in revised_labels}) != len(revised_labels):
        raise ValueError("Renaming would collide image paths")
    recipes = {row["recipe"] for row in labels}
    for recipe in recipes:
        for old, new in names.items():
            source = dataset / "images" / recipe / old
            if source.exists():
                target = source.with_name(new)
                if target.exists():
                    raise ValueError(f"Target already exists: {target}")
    for recipe in recipes:
        for old, new in names.items():
            source = dataset / "images" / recipe / old
            if source.exists():
                source.rename(source.with_name(new))
    for filename, rows in (("labels.jsonl", revised_labels),
                           ("provenance.jsonl", revised_provenance)):
        (dataset / filename).write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))
    manifest_path = dataset / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["labels_sha256"] = digest(dataset / "labels.jsonl")
    manifest["provenance_sha256"] = digest(dataset / "provenance.jsonl")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    verify(dataset)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--names", required=True, type=Path,
                        help="JSON object mapping old capture-group names to new names")
    args = parser.parse_args()
    rename_groups(args.dataset, json.loads(args.names.read_text()))


if __name__ == "__main__":
    main()
