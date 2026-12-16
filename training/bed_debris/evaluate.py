"""Run the held-out image-level alarm smoke test once per candidate model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from PIL import Image

from training.bed_debris.dataset import IMAGE_HEIGHT, IMAGE_WIDTH, image_transform
from training.bed_debris.metrics import confusion
from training.bed_debris.model import create_model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--smoke-test", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = create_model(pretrained=False, pooling=checkpoint.get("pooling", "average"),
                         architecture=checkpoint.get("architecture", "mobilenet_v3_small"))
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device).eval()
    transform = image_transform(training=False,
                                image_size=tuple(checkpoint.get("image_size", (IMAGE_WIDTH, IMAGE_HEIGHT))))
    rows = [row for row in (json.loads(line) for line in args.smoke_test.read_text().splitlines())
            if row.get("lighting") != "off" and Path(row["image"]).name.startswith("up-")]
    results = []
    with torch.inference_mode():
        for row in rows:
            with Image.open(args.image_root / row["image"]) as image:
                tensor = transform(image.convert("RGB")).unsqueeze(0).to(device)
            score = torch.sigmoid(model(tensor)).item()
            results.append({"image": row["image"], "expected_alarm": row["expected_alarm"],
                            "score": score, "alarm": score >= args.threshold})
    metrics = confusion([r["score"] for r in results],
                        [int(r["expected_alarm"]) for r in results], args.threshold)
    report = {"threshold": args.threshold, "metrics": metrics, "frames": results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
