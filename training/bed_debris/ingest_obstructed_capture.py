"""Add a reviewed obstruction capture without labeling frames before visibility."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from PIL import Image, ImageStat

from training.bed_debris.archive_utils import MIN_MEAN_GRAY, MIN_STD_GRAY, read_jsonl
from training.bed_debris.ingest_clear_capture import write_jsonl


def ingest(source: Path, capture: Path, image_root: Path, split: str,
           output: Path, first_visible_up: str) -> None:
    if split not in {"train", "validation", "test"}:
        raise ValueError(f"Invalid split: {split}")
    if output.exists():
        raise ValueError(f"Output already exists: {output}")
    meta = json.loads((capture / "capture.json").read_text())
    if split != "test" and (meta.get("data_role") == "acceptance_only" or
                            any(part.startswith("acceptance-") for part in capture.parts)):
        raise ValueError("Acceptance captures cannot be used for training or validation")
    if meta["condition"] != "obstructed":
        raise ValueError("Capture is not recorded as obstructed")
    plate, run = meta["physical_plate_id"], capture.name
    frames = read_jsonl(capture / "manifest.jsonl")
    if not frames or not any(row["file"] == first_visible_up and
                             row["sweep"].startswith("up-") for row in frames):
        raise ValueError("First visible image must exist on the light-on ascent")
    old_index = read_jsonl(source / "images.jsonl")
    if any(row["run"] == run for row in old_index):
        raise ValueError(f"Run already exists: {run}")
    first_index = next(i for i, row in enumerate(frames)
                       if row["file"] == first_visible_up)
    new_index, new_labels = [], []
    for i, frame in enumerate(frames):
        if frame["physical_plate_id"] != plate or frame["condition"] != "obstructed":
            raise ValueError(f"Inconsistent capture manifest at frame {i}")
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
        usable = light_on and stat.mean[0] >= MIN_MEAN_GRAY and stat.stddev[0] >= MIN_STD_GRAY
        visible = i >= first_index and frame["sweep"] in {"up-lower", "up-upper", "down-upper"}
        row = {
            "bytes": frame["bytes"], "captured_utc": frame["captured_utc"],
            "exclusion_reason": (None if usable else
                                 "light_off" if not light_on else "insufficient_visible_detail"),
            "height": height, "human_present": False, "image": image,
            "kind": "debris", "lighting": frame["lighting"],
            "mean_gray": round(stat.mean[0], 2), "physical_plate_id": plate,
            "plate": plate, "plate_identity_verified": True,
            "presence_label": "visible" if visible else "needs_review",
            "run": run, "sequence_index": i, "source_label": "debris_candidate",
            "split": split, "std_gray": round(stat.stddev[0], 2),
            "sweep": frame["sweep"], "usable": usable, "width": width,
        }
        new_index.append(row)
        if split != "test" and usable and visible:
            new_labels.append({"image": image, "label": 1, "split": split,
                               "run": run, "physical_plate_id": plate,
                               "lighting": frame["lighting"]})
    new_run = {
        "expected_alarm_during_sweep": True,
        "first_capture_utc": frames[0]["captured_utc"],
        "frames": len(frames), "kind": "debris",
        "last_capture_utc": frames[-1]["captured_utc"],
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
    plate_map = json.loads((source / "physical-plate-map.json").read_text())
    plate_map["debris"][run] = plate
    (output / "physical-plate-map.json").write_text(json.dumps(plate_map, indent=2) + "\n")
    split_map = json.loads((source / "split-map.json").read_text())
    split_map[f"debris/{run}"] = split
    (output / "split-map.json").write_text(json.dumps(split_map, indent=2) + "\n")
    visibility = json.loads((source / "visibility-review.json").read_text())
    visibility[run] = {"first_visible_image": (capture / first_visible_up).relative_to(image_root).as_posix()}
    (output / "visibility-review.json").write_text(json.dumps(visibility, indent=2) + "\n")
    print(f"Added {run}: {len(frames)} frames, {len(new_labels)} labels, split={split}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "capture", "image-root", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--split", choices=("train", "validation", "test"), required=True)
    parser.add_argument("--first-visible-up", required=True)
    args = parser.parse_args()
    ingest(args.source, args.capture, args.image_root, args.split,
           args.output, args.first_visible_up)


if __name__ == "__main__":
    main()
