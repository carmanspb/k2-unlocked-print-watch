"""Score numbered rising captures with two-frame confirmation timing."""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import torch
from PIL import Image

from training.bed_debris.dataset import IMAGE_HEIGHT, IMAGE_WIDTH, image_transform
from training.bed_debris.metrics import consecutive_confirmations
from training.bed_debris.model import create_model


def load_model(checkpoint_path: Path):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = create_model(pretrained=False, pooling=checkpoint.get("pooling", "average"),
                         architecture=checkpoint.get("architecture", "mobilenet_v3_small"))
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device).eval()
    transform = image_transform(training=False, image_size=tuple(
        checkpoint.get("image_size", (IMAGE_WIDTH, IMAGE_HEIGHT))))
    return model, transform, device


@torch.inference_mode()
def score_images(model, transform, device, folder: Path, rows: list[dict]) -> list[dict]:
    scored = []
    for index, row in enumerate(rows, 1):
        name = row["file"]
        with Image.open(folder / name) as opened:
            tensor = transform(opened.convert("RGB")).unsqueeze(0).to(device)
        scored.append({"frame": index, "file": name,
                       "captured_utc": row.get("captured_utc"),
                       "score": torch.sigmoid(model(tensor)).item()})
    return scored


def summarize(frames: list[dict], first_visible: int | None, threshold: float) -> dict:
    pairs = consecutive_confirmations(frames, threshold)
    result = {"threshold": threshold,
              "first_pair": [frames[pairs[0][0]]["frame"], frames[pairs[0][1]]["frame"]]
              if pairs else None,
              "first_confirmed_frame": frames[pairs[0][1]]["frame"] if pairs else None,
              "confirmation_pairs": len(pairs)}
    if first_visible is None:
        return result
    result["first_visible_frame"] = first_visible
    result["pre_visible_pairs"] = sum(frames[b]["frame"] < first_visible for _, b in pairs)
    valid = next(((a, b) for a, b in pairs if frames[a]["frame"] >= first_visible), None)
    result["first_valid_pair"] = ([frames[valid[0]]["frame"], frames[valid[1]]["frame"]]
                                  if valid else None)
    result["first_valid_confirmation_frame"] = frames[valid[1]]["frame"] if valid else None
    if valid:
        start = frames[first_visible - 1].get("captured_utc")
        end = frames[valid[1]].get("captured_utc")
        result["seconds_after_first_visible"] = (
            (datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds()
            if start and end else None)
    else:
        result["seconds_after_first_visible"] = None
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--captures", type=Path, required=True)
    parser.add_argument("--appearance", type=Path, required=True)
    parser.add_argument("--clear-dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--thresholds", type=float, nargs="+", default=[0.6, 0.7, 0.8, 0.9])
    args = parser.parse_args()
    first = {}
    with args.appearance.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if row["run"] not in first:
                first[row["run"]] = int(row["first_frame"])
    model, transform, device = load_model(args.checkpoint)
    results = {}
    for manifest in sorted(args.captures.glob("plate-*/*/manifest.jsonl")):
        folder = manifest.parent
        rows = [json.loads(line) for line in manifest.read_text().splitlines()]
        rows = [row for row in rows if row.get("lighting") == "on" and
                row.get("sweep", "").startswith("up-")]
        frames = score_images(model, transform, device, folder, rows)
        results[f"{folder.parent.name}/{folder.name}"] = {"plate": folder.parent.name,
                                "run": folder.name, "frames": frames,
                                "appearance_reviewed": folder.name in first,
                                "thresholds": [summarize(frames, first.get(folder.name), threshold)
                                               for threshold in args.thresholds]}
    if args.clear_dir:
        files = sorted(args.clear_dir.glob("up-lower-*.jpg")) + sorted(
            args.clear_dir.glob("up-upper-*.jpg"))
        frames = score_images(model, transform, device, args.clear_dir,
                              [{"file": path.name} for path in files])
        results["clear-plate04-repeat-02"] = {"plate": "plate-04", "frames": frames,
                                               "thresholds": [summarize(frames, None, threshold)
                                                              for threshold in args.thresholds]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Scored {len(results)} runs on {device}")


if __name__ == "__main__":
    main()
