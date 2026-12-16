"""Generate reproducible clear-plate stress frames without mixing augmentation types."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image

from training.bed_debris.prepare_controlled_dataset import recipe_seed, transform


RECIPES = {
    "bright_cool": {"brightness": 1.25, "contrast": 1.05,
                    "saturation": 1.2, "hue_degrees": -14},
    "dim_warm": {"brightness": 0.75, "contrast": 0.9,
                 "saturation": 0.8, "hue_degrees": 14},
    "low_sat_dim": {"brightness": 0.7, "contrast": 0.9,
                    "saturation": 0.45, "hue_degrees": 7},
    "sensor_noise": {"brightness": 1.0, "contrast": 1.0,
                     "saturation": 1.0, "hue_degrees": 0, "noise_sigma": 5.0},
    "mild_warp": {"brightness": 1.0, "contrast": 1.0,
                  "saturation": 1.0, "hue_degrees": 0,
                  "warp_x_pixels": 3.0, "warp_y_pixels": -2.0},
}


def build(source: Path, output: Path) -> int:
    if output.exists():
        raise ValueError(f"Output already exists: {output}")
    frames = sorted(source.glob("up-lower-*.jpg")) + sorted(source.glob("up-upper-*.jpg"))
    if len(frames) != 79:
        raise ValueError(f"Expected 79 clear plate-04 frames, got {len(frames)}")
    output.mkdir(parents=True)
    manifest = []
    for index, path in enumerate(frames, 1):
        source_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        with Image.open(path) as opened:
            image = opened.convert("RGB")
        if image.size != (640, 360):
            raise ValueError(f"Unexpected frame size: {path}: {image.size}")
        for recipe_name, recipe in RECIPES.items():
            seed = recipe_seed(path.name, recipe_name)
            variant = transform(image, recipe, seed=seed)
            target = output / recipe_name / path.name
            target.parent.mkdir(exist_ok=True)
            variant.save(target, format="JPEG", quality=92, subsampling=0)
            manifest.append({"frame": index, "source": path.name,
                             "source_sha256": source_hash,
                             "image": target.relative_to(output).as_posix(),
                             "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
                             "recipe": recipe_name, "seed": seed if recipe_name == "sensor_noise" else None,
                             "label": "clear", "purpose": "synthetic_stress_not_independent_acceptance"})
    (output / "manifest.jsonl").write_text("".join(json.dumps(row, sort_keys=True) + "\n"
                                                    for row in manifest))
    (output / "recipes.json").write_text(json.dumps(RECIPES, indent=2) + "\n")
    return len(manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(build(args.source, args.output))
