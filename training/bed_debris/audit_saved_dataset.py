"""Audit a saved, reviewed bed-debris dataset before training."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageStat


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def position(path: str) -> tuple[int, int]:
    stem = Path(path).stem
    sweep, index = stem.rsplit("-", 1)
    return {"up-lower": 0, "up-upper": 1}[sweep], int(index)


def audit(dataset: Path, heldout: Path) -> dict:
    labels = read_jsonl(dataset / "labels.jsonl")
    provenance = read_jsonl(dataset / "provenance.jsonl")
    plan = json.loads((dataset / "build-plan.json").read_text())
    by_image = {row["image"]: row for row in provenance}
    errors: list[str] = []
    if len(by_image) != len(provenance) or len(labels) != len(provenance):
        errors.append("Labels and provenance are not one-to-one")
    by_source: dict[str, list[dict]] = defaultdict(list)
    run_splits: dict[str, set[str]] = defaultdict(set)
    unrecorded_min = 255.0
    for row in labels:
        image = dataset / "images" / row["image"]
        source = row["source_image"]
        by_source[source].append(row)
        run_splits[row["run"]].add(row["split"])
        if row["recipe"] == "mild_warp" or row["review_status"] == "pending":
            errors.append(f"Unreviewed or warped image: {row['image']}")
        if row["lighting"] == "off":
            errors.append(f"Light-off image: {row['image']}")
        if row["label"] and row["run"] in plan["first_reliable_positive"]:
            if position(source) < position(plan["first_reliable_positive"][row["run"]]):
                errors.append(f"Positive before reliable appearance: {row['image']}")
        if not image.is_file() or row["image"] not in by_image:
            errors.append(f"Missing image or provenance: {row['image']}")
            continue
        proof = by_image[row["image"]]
        if any(row[key] != proof[key] for key in
               ("source_image", "recipe", "label", "split", "physical_plate_id", "run")):
            errors.append(f"Label/provenance mismatch: {row['image']}")
        if hashlib.sha256(image.read_bytes()).hexdigest() != proof["sha256"]:
            errors.append(f"Checksum mismatch: {row['image']}")
        with Image.open(image) as opened:
            if opened.size != tuple(plan["input_size"]):
                errors.append(f"Size mismatch: {row['image']}")
            if row["lighting"] == "unrecorded" and row["recipe"] == "original":
                unrecorded_min = min(unrecorded_min,
                                     ImageStat.Stat(opened.convert("L")).mean[0])
    if unrecorded_min < 50:
        errors.append(f"Unrecorded lighting has a dark original frame: {unrecorded_min:.1f}")
    for source, rows in by_source.items():
        if len({(row["label"], row["split"], row["physical_plate_id"], row["run"])
                for row in rows}) != 1:
            errors.append(f"Variant labels differ: {source}")
        expected = ({"original", *plan["recipes"]} if rows[0]["split"] == "train"
                    else {"original"})
        if {row["recipe"] for row in rows} != expected:
            errors.append(f"Missing or extra variant: {source}")
    if any(len(splits) != 1 for splits in run_splits.values()):
        errors.append("Capture run spans training and validation")
    heldout_images = {row["image"] for row in read_jsonl(heldout)}
    overlap = {row["source_image"] for row in labels if row["split"] == "train"} & heldout_images
    if overlap:
        errors.append(f"Training/heldout source overlap: {len(overlap)}")
    return {"status": "passed" if not errors else "failed", "errors": errors,
            "images": len(labels), "source_frames": len(by_source),
            "runs": len(run_splits), "recipes": dict(Counter(row["recipe"] for row in labels)),
            "lighting": dict(Counter(row["lighting"] for row in labels)),
            "minimum_unrecorded_original_mean_gray": round(unrecorded_min, 1),
            "heldout_source_overlap": len(overlap)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--heldout", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.dataset, args.heldout)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))
    if report["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
