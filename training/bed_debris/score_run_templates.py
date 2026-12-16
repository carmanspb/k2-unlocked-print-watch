"""Score a checkpoint on the unchanged obstruction and clear sweep templates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from PIL import Image

from training.bed_debris.dataset import image_transform
from training.bed_debris.model import create_model


def score(template: Path, root: Path, model, transform, device, output: Path) -> None:
    runs = json.loads(template.read_text())
    with torch.inference_mode():
        for key, run in runs.items():
            prior_thresholds = run.pop("thresholds", None)
            if prior_thresholds and "first_visible_frame" in prior_thresholds[0]:
                run["first_visible_frame"] = prior_thresholds[0]["first_visible_frame"]
            plate, name = key.split("/", 1)
            for frame in run["frames"]:
                path = root / plate / name / frame["file"]
                if not path.is_file():
                    raise FileNotFoundError(path)
                with Image.open(path) as source:
                    tensor = transform(source.convert("RGB")).unsqueeze(0).to(device)
                frame["score"] = torch.sigmoid(model(tensor)).item()
    output.write_text(json.dumps(runs, indent=2) + "\n")
    print(f"Scored {len(runs)} runs and wrote {output}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--object-template", type=Path, required=True)
    parser.add_argument("--object-root", type=Path, required=True)
    parser.add_argument("--clear-template", type=Path, required=True)
    parser.add_argument("--clear-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = create_model(pretrained=False, pooling=checkpoint["pooling"],
                         architecture=checkpoint["architecture"])
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device).eval()
    transform = image_transform(training=False, image_size=tuple(checkpoint["image_size"]))
    args.output.mkdir(parents=True, exist_ok=True)
    score(args.object_template, args.object_root, model, transform, device,
          args.output / "obstructed.json")
    score(args.clear_template, args.clear_root, model, transform, device,
          args.output / "clear.json")


if __name__ == "__main__":
    main()
