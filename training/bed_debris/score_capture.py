"""Score one captured sweep with the same preprocessing as evaluation."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import torch
from PIL import Image

from training.bed_debris.dataset import IMAGE_HEIGHT, IMAGE_WIDTH, image_transform
from training.bed_debris.model import create_model


def elapsed_seconds(start: str | None, end: str | None) -> float | None:
    if not start or not end:
        return None
    return (datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.70)
    args = parser.parse_args()
    if not 0 < args.threshold < 1:
        parser.error("threshold must be between 0 and 1")

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = create_model(
        pretrained=False,
        pooling=checkpoint.get("pooling", "average"),
        architecture=checkpoint.get("architecture", "mobilenet_v3_small"),
    )
    model.load_state_dict(checkpoint["state_dict"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    transform = image_transform(
        training=False,
        image_size=tuple(checkpoint.get("image_size", (IMAGE_WIDTH, IMAGE_HEIGHT))),
    )

    records = [json.loads(line) for line in (args.capture / "manifest.jsonl").read_text().splitlines()]
    records.sort(key=lambda row: int(Path(row["file"]).stem.split("-")[-1]))
    frames = []
    with torch.inference_mode():
        for row in records:
            with Image.open(args.capture / row["file"]) as image:
                tensor = transform(image.convert("RGB")).unsqueeze(0).to(device)
            score = torch.sigmoid(model(tensor)).item()
            frames.append({
                "frame": row["file"],
                "captured_utc": row.get("captured_utc"),
                "score": score,
                "above_threshold": score >= args.threshold,
            })

    first_pair = next(
        (i for i in range(1, len(frames))
         if frames[i - 1]["above_threshold"] and frames[i]["above_threshold"]),
        None,
    )
    breakdown = json.loads((args.capture / "breakdown.json").read_text())
    first_visible = breakdown.get("first_appearance")
    visible_row = next((row for row in frames if row["frame"] == first_visible), None)
    visible_index = next((i for i, row in enumerate(frames)
                          if row["frame"] == first_visible), None)
    first_pair_after_visible = next(
        (i for i in range(1, len(frames))
         if visible_index is not None and i - 1 >= visible_index
         and frames[i - 1]["above_threshold"] and frames[i]["above_threshold"]),
        None,
    )
    delay = (elapsed_seconds(visible_row["captured_utc"],
                             frames[first_pair]["captured_utc"])
             if first_pair is not None and visible_row is not None else None)
    result = {
        "checkpoint": str(args.checkpoint),
        "threshold": args.threshold,
        "first_visible": first_visible,
        "first_confirmed_pair": (
            [frames[first_pair - 1]["frame"], frames[first_pair]["frame"]]
            if first_pair is not None else None
        ),
        "pre_visible_confirmation": (
            first_pair is not None and visible_index is not None
            and first_pair - 1 < visible_index
        ),
        "first_confirmed_pair_after_visible": (
            [frames[first_pair_after_visible - 1]["frame"],
             frames[first_pair_after_visible]["frame"]]
            if first_pair_after_visible is not None else None
        ),
        "confirmation_delay_from_first_visible_seconds": delay,
        "post_visible_confirmation_delay_seconds": (
            elapsed_seconds(visible_row["captured_utc"],
                            frames[first_pair_after_visible]["captured_utc"])
            if first_pair_after_visible is not None and visible_row is not None else None
        ),
        "frames": frames,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key != "frames"}))


if __name__ == "__main__":
    main()
