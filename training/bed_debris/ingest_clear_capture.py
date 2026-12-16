"""Add a verified clear capture as one independent dataset run.

This prepares metadata only. The original JPEGs and capture manifest stay in
their capture folder until package_shards creates reproducible ZIP archives.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from PIL import Image, ImageStat

from training.bed_debris.archive_utils import MIN_MEAN_GRAY, MIN_STD_GRAY, read_jsonl


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def ingest(source: Path, capture: Path, image_root: Path, split: str,
           output: Path) -> None:
    if split not in {"train", "validation", "test"}:
        raise ValueError(f"Invalid split: {split}")
    if output.exists():
        raise ValueError(f"Output already exists: {output}")
    meta = json.loads((capture / "capture.json").read_text())
    if meta["condition"] != "clear":
        raise ValueError("Capture is not recorded as clear")
    plate = meta["physical_plate_id"]
    run = capture.name
    rows = read_jsonl(capture / "manifest.jsonl")
    if not rows:
        raise ValueError("Capture has no frames")
    old_index = read_jsonl(source / "images.jsonl")
    if any(row["run"] == run for row in old_index):
        raise ValueError(f"Run already exists: {run}")
    new_index = []
    new_labels = []
    for sequence_index, frame in enumerate(rows):
        if frame["physical_plate_id"] != plate or frame["condition"] != "clear":
            raise ValueError(f"Inconsistent capture manifest at frame {sequence_index}")
        path = capture / frame["file"]
        image = path.relative_to(image_root).as_posix()
        with Image.open(path) as jpeg:
            jpeg.verify()
        with Image.open(path) as jpeg:
            width, height = jpeg.size
            stat = ImageStat.Stat(jpeg.convert("L"))
        if path.stat().st_size != frame["bytes"]:
            raise ValueError(f"Frame size changed: {path}")
        light_on = frame["lighting"] != "off"
        visible_detail = (light_on and stat.mean[0] >= MIN_MEAN_GRAY
                          and stat.stddev[0] >= MIN_STD_GRAY)
        row = {
            "bytes": frame["bytes"], "captured_utc": frame["captured_utc"],
            "exclusion_reason": (None if visible_detail else
                                 "light_off" if not light_on else "insufficient_visible_detail"),
            "height": height, "human_present": False,
            "image": image, "kind": "empty", "lighting": frame["lighting"],
            "mean_gray": round(stat.mean[0], 2), "physical_plate_id": plate,
            "plate": plate, "plate_identity_verified": True,
            "presence_label": "empty", "run": run,
            "sequence_index": sequence_index, "source_label": "empty",
            "split": split, "std_gray": round(stat.stddev[0], 2),
            "sweep": frame["sweep"], "usable": visible_detail, "width": width,
        }
        new_index.append(row)
        if split != "test" and visible_detail:
            new_labels.append({"image": image, "label": 0, "split": split,
                               "run": run, "physical_plate_id": plate,
                               "lighting": frame["lighting"]})
    new_run = {
        "expected_alarm_during_sweep": False,
        "first_capture_utc": rows[0]["captured_utc"], "frames": len(rows),
        "kind": "empty", "last_capture_utc": rows[-1]["captured_utc"],
        "physical_plate_id": plate, "plate": plate, "run": run,
        "split": split, "usable_frames": sum(row["usable"] for row in new_index),
        "visibility_review_complete": False,
    }
    output.mkdir(parents=True)
    for path in source.iterdir():
        if path.is_file():
            shutil.copy2(path, output / path.name)
    write_jsonl(output / "images.jsonl", old_index + new_index)
    write_jsonl(output / "runs.jsonl", read_jsonl(source / "runs.jsonl") + [new_run])
    write_jsonl(output / "labels.jsonl", read_jsonl(source / "labels.jsonl") + new_labels)
    smoke = read_jsonl(source / "alarm-smoke-test.jsonl")
    if split == "test":
        upper = [row for row in new_index if row["sweep"] == "up-upper" and row["usable"]]
        step = max(1, len(upper) // 8)
        smoke.extend({"image": row["image"], "expected_alarm": False}
                     for row in upper[::step][:8])
    write_jsonl(output / "alarm-smoke-test.jsonl", smoke)
    plate_map = json.loads((source / "physical-plate-map.json").read_text())
    plate_map["empty"][run] = plate
    (output / "physical-plate-map.json").write_text(json.dumps(plate_map, indent=2) + "\n")
    split_map = json.loads((source / "split-map.json").read_text())
    split_map[f"empty/{run}"] = split
    (output / "split-map.json").write_text(json.dumps(split_map, indent=2) + "\n")
    print(f"Added {run}: {len(rows)} frames, {len(new_labels)} labels, split={split}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "capture", "image-root", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--split", choices=("train", "validation", "test"), required=True)
    args = parser.parse_args()
    ingest(args.source, args.capture, args.image_root, args.split, args.output)


if __name__ == "__main__":
    main()
