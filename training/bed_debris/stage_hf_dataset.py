"""Stage and verify the reviewed bed dataset as ordinary Hugging Face folders."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def stage(source: Path, output: Path) -> dict:
    if output.exists():
        raise ValueError(f"Output already exists: {output}")
    labels = [json.loads(line) for line in (source / "labels.jsonl").read_text().splitlines()]
    provenance = [json.loads(line) for line in (source / "provenance.jsonl").read_text().splitlines()]
    hashes = {row["image"]: row["sha256"] for row in provenance}
    if len(hashes) != len(labels) or len(hashes) != len(provenance):
        raise ValueError("Labels and provenance must contain the same unique images")
    output.mkdir(parents=True)
    for name in ("labels.jsonl", "provenance.jsonl"):
        shutil.copy2(source / name, output / name)
    if (source / "plate-registry.json").exists():
        shutil.copy2(source / "plate-registry.json", output / "plate-registry.json")
    if (source / "augmentation-recipes.json").exists():
        shutil.copy2(source / "augmentation-recipes.json", output / "augmentation-recipes.json")
    for row in labels:
        relative = Path(row["image"])
        if relative.is_absolute() or ".." in relative.parts or len(relative.parts) < 3:
            raise ValueError(f"Unsafe image path: {relative}")
        original = source / "images" / relative
        if digest(original) != hashes[row["image"]]:
            raise ValueError(f"Source checksum mismatch: {relative}")
        target = output / "images" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(original, target)
    manifest = {
        "format": 1,
        "task": "bed_obstruction",
        "label_count": len(labels),
        "train_count": sum(row["split"] == "train" for row in labels),
        "validation_count": sum(row["split"] == "validation" for row in labels),
        "test_count": sum(row["split"] == "test" for row in labels),
        "labels_sha256": digest(output / "labels.jsonl"),
        "provenance_sha256": digest(output / "provenance.jsonl"),
    }
    if (output / "plate-registry.json").exists():
        manifest["plate_registry_sha256"] = digest(output / "plate-registry.json")
    if (output / "augmentation-recipes.json").exists():
        manifest["augmentation_recipes_sha256"] = digest(output / "augmentation-recipes.json")
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def verify(directory: Path) -> dict:
    manifest = json.loads((directory / "manifest.json").read_text())
    for name, key in (("labels.jsonl", "labels_sha256"),
                      ("provenance.jsonl", "provenance_sha256")):
        if digest(directory / name) != manifest[key]:
            raise ValueError(f"Checksum mismatch: {name}")
    registry = None
    if "plate_registry_sha256" in manifest:
        registry_path = directory / "plate-registry.json"
        if digest(registry_path) != manifest["plate_registry_sha256"]:
            raise ValueError("Checksum mismatch: plate-registry.json")
        registry = json.loads(registry_path.read_text())
    for filename, key in (("README.md", "card_sha256"), ("LICENSE", "license_sha256"),
                          ("augmentation-recipes.json", "augmentation_recipes_sha256")):
        if key in manifest and digest(directory / filename) != manifest[key]:
            raise ValueError(f"Checksum mismatch: {filename}")
    labels = [json.loads(line) for line in (directory / "labels.jsonl").read_text().splitlines()]
    provenance = [json.loads(line) for line in (directory / "provenance.jsonl").read_text().splitlines()]
    if any(row["split"] not in {"train", "validation", "test"} for row in labels):
        raise ValueError("Unknown dataset split")
    source_splits = {}
    for row in labels:
        source = row.get("source_image", row["image"])
        previous = source_splits.setdefault(source, row["split"])
        if previous != row["split"]:
            raise ValueError(f"Source frame crosses dataset splits: {source}")
        if row["split"] == "test" and not row["image"].startswith("original/test/"):
            raise ValueError(f"Test frame has unexpected path: {row['image']}")
    if "augmentation_recipes_sha256" in manifest:
        recipes = json.loads((directory / "augmentation-recipes.json").read_text())
        originals = [row for row in labels if row["recipe"] == "original"]
        varied_sources = {row["source_image"] for row in labels if row["recipe"] != "original"}
        if (len(originals) != recipes["base_image_count"] or
                len(varied_sources) != recipes["base_images_with_four_variants"] or
                len(originals) - len(varied_sources) != recipes["base_images_without_variants"]):
            raise ValueError("Augmentation counts differ from labels")
    hashes = {row["image"]: row["sha256"] for row in provenance}
    if len(labels) != manifest["label_count"] or len(hashes) != len(labels):
        raise ValueError("Image count differs from manifest")
    for row in labels:
        relative = Path(row["image"])
        if relative.is_absolute() or ".." in relative.parts or len(relative.parts) < 3:
            raise ValueError(f"Unsafe image path: {relative}")
        if digest(directory / "images" / relative) != hashes[row["image"]]:
            raise ValueError(f"Image checksum mismatch: {relative}")
        if registry is not None:
            plate = registry[row["physical_plate_id"]]
            if relative.parts[2] != plate["folder"] or row["physical_plate_name"] != plate["name"]:
                raise ValueError(f"Plate identity mismatch: {relative}")
    if sum(row["split"] == "train" for row in labels) != manifest["train_count"]:
        raise ValueError("Train count differs from manifest")
    if sum(row["split"] == "validation" for row in labels) != manifest["validation_count"]:
        raise ValueError("Validation count differs from manifest")
    if sum(row["split"] == "test" for row in labels) != manifest.get("test_count", 0):
        raise ValueError("Test count differs from manifest")
    for relative, expected in manifest.get("breakdowns_sha256", {}).items():
        path = Path(relative)
        if path.is_absolute() or ".." in path.parts or digest(directory / path) != expected:
            raise ValueError(f"Breakdown checksum mismatch: {relative}")
        breakdown = json.loads((directory / path).read_text())
        folder = path.parent.relative_to("images").as_posix()
        group = sorted((row for row in labels if Path(row["image"]).parent.as_posix() == folder),
                       key=lambda row: Path(row["image"]).name)
        expected_frames = [{"frame": Path(row["image"]).name, "label": int(row["label"])}
                           for row in group]
        actual_frames = [{"frame": row["frame"], "label": row["label"]}
                         for row in breakdown["frames"]]
        first = next((row["frame"] for row in expected_frames if row["label"] == 1), None)
        if not group or actual_frames != expected_frames or breakdown["first_appearance"] != first:
            raise ValueError(f"Breakdown differs from labels: {relative}")
    for relative, expected in manifest.get("breakdown_pages_sha256", {}).items():
        path = Path(relative)
        if path.is_absolute() or ".." in path.parts or digest(directory / path) != expected:
            raise ValueError(f"Breakdown page checksum mismatch: {relative}")
    for relative, expected in manifest.get("capture_manifests_sha256", {}).items():
        path = Path(relative)
        if path.is_absolute() or ".." in path.parts or digest(directory / path) != expected:
            raise ValueError(f"Capture manifest checksum mismatch: {relative}")
        folder = path.parent.relative_to("images").as_posix()
        group = sorted((row for row in labels if Path(row["image"]).parent.as_posix() == folder),
                       key=lambda row: Path(row["image"]).name)
        frames = [json.loads(line) for line in (directory / path).read_text().splitlines()]
        if (not group or [row["file"] for row in frames] !=
                [Path(row["image"]).name for row in group]):
            raise ValueError(f"Capture manifest differs from labels: {relative}")
    if "sweep_index_sha256" in manifest and digest(directory / "SWEEPS.md") != manifest["sweep_index_sha256"]:
        raise ValueError("Sweep index checksum mismatch")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("stage", "verify"))
    parser.add_argument("--source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "stage":
        if args.source is None:
            parser.error("--source is required when staging")
        result = stage(args.source, args.output)
    else:
        result = verify(args.output)
    print(f"{result['label_count']} labeled images")


if __name__ == "__main__":
    main()
