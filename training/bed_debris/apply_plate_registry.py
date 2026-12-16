"""Put staged images under verified physical plate names and update labels."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from training.bed_debris.stage_hf_dataset import digest, verify


def apply_registry(dataset: Path, registry: dict[str, dict[str, str]]) -> None:
    verify(dataset)
    if len({item["folder"] for item in registry.values()}) != len(registry):
        raise ValueError("Plate folders must be unique")
    for plate_id, item in registry.items():
        if not item["folder"].startswith(plate_id + "-") or "/" in item["folder"]:
            raise ValueError(f"Invalid plate folder for {plate_id}")
    labels = [json.loads(line) for line in (dataset / "labels.jsonl").read_text().splitlines()]
    provenance = [json.loads(line) for line in (dataset / "provenance.jsonl").read_text().splitlines()]

    def revised(row: dict) -> dict:
        row = dict(row)
        item = registry[row["physical_plate_id"]]
        image = Path(row["image"])
        parts = list(image.parts)
        if len(parts) < 4:
            raise ValueError(f"Unexpected image path: {image}")
        parts[2] = item["folder"]
        row["image"] = str(Path(*parts))
        source = list(Path(row["source_image"]).parts)
        if len(source) < 3:
            raise ValueError(f"Unexpected source image path: {row['source_image']}")
        source[1] = item["folder"]
        row["source_image"] = str(Path(*source))
        row["physical_plate_name"] = item["name"]
        return row

    changed_labels = [revised(row) for row in labels]
    changed_provenance = [revised(row) for row in provenance]
    moves = [(dataset / "images" / old["image"], dataset / "images" / new["image"])
             for old, new in zip(labels, changed_labels)]
    if len({str(target) for _, target in moves}) != len(moves):
        raise ValueError("Plate renaming would collide image paths")
    for source, target in moves:
        if not source.is_file() or (source != target and target.exists()):
            raise ValueError(f"Missing source or occupied target: {source} -> {target}")
    for source, target in moves:
        if source != target:
            target.parent.mkdir(parents=True, exist_ok=True)
            source.rename(target)
    for name, rows in (("labels.jsonl", changed_labels),
                       ("provenance.jsonl", changed_provenance)):
        (dataset / name).write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))
    registry_path = dataset / "plate-registry.json"
    registry_path.write_text(json.dumps(registry, indent=2) + "\n")
    manifest_path = dataset / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["labels_sha256"] = digest(dataset / "labels.jsonl")
    manifest["provenance_sha256"] = digest(dataset / "provenance.jsonl")
    manifest["plate_registry_sha256"] = digest(registry_path)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    verify(dataset)
    for path in sorted((dataset / "images").rglob("*"), reverse=True):
        if path.is_dir() and not any(path.iterdir()):
            path.rmdir()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--registry", required=True, type=Path)
    args = parser.parse_args()
    apply_registry(args.dataset, json.loads(args.registry.read_text()))


if __name__ == "__main__":
    main()
