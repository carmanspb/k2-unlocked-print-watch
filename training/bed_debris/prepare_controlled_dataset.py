"""Build saved, deterministic light-on variants for the obstruction classifier.

No validation or test frame is transformed. The output remains pending review;
training must use --augmentation-profile none after review is complete.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))


def transform(image: Image.Image, recipe: dict, *, seed: int = 0) -> Image.Image:
    image = ImageEnhance.Brightness(image).enhance(recipe["brightness"])
    image = ImageEnhance.Contrast(image).enhance(recipe["contrast"])
    image = ImageEnhance.Color(image).enhance(recipe["saturation"])
    hsv = np.asarray(image.convert("HSV")).copy()
    hsv[:, :, 0] = (hsv[:, :, 0].astype(np.int16) +
                    round(recipe["hue_degrees"] * 256 / 360)) % 256
    image = Image.fromarray(hsv, "HSV").convert("RGB")
    if recipe.get("warp_x_pixels", 0) or recipe.get("warp_y_pixels", 0):
        image = warp(image, recipe.get("warp_x_pixels", 0), recipe.get("warp_y_pixels", 0))
    if recipe.get("noise_sigma", 0):
        pixels = np.asarray(image, dtype=np.float32)
        noise = np.random.default_rng(seed).normal(0, recipe["noise_sigma"], pixels.shape)
        image = Image.fromarray(np.clip(np.rint(pixels + noise), 0, 255).astype(np.uint8), "RGB")
    return image


def warp(image: Image.Image, x_pixels: float, y_pixels: float) -> Image.Image:
    """Apply a fixed interior warp; border coordinates stay in place."""
    pixels = np.asarray(image, dtype=np.float32)
    height, width = pixels.shape[:2]
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    envelope = (np.sin(np.pi * xx / max(width - 1, 1)) *
                np.sin(np.pi * yy / max(height - 1, 1)))
    sx = np.clip(xx + x_pixels * envelope, 0, width - 1)
    sy = np.clip(yy + y_pixels * envelope, 0, height - 1)
    x0, y0 = np.floor(sx).astype(np.int32), np.floor(sy).astype(np.int32)
    x1, y1 = np.minimum(x0 + 1, width - 1), np.minimum(y0 + 1, height - 1)
    wx, wy = (sx - x0)[..., None], (sy - y0)[..., None]
    result = (pixels[y0, x0] * (1 - wx) * (1 - wy) +
              pixels[y0, x1] * wx * (1 - wy) +
              pixels[y1, x0] * (1 - wx) * wy +
              pixels[y1, x1] * wx * wy)
    return Image.fromarray(np.clip(result, 0, 255).astype(np.uint8), "RGB")


def recipe_seed(source_image: str, recipe: str) -> int:
    return int.from_bytes(hashlib.sha256((source_image + "|" + recipe).encode()).digest()[:8],
                          "big")


def sweep_position(path: str) -> tuple[int, int]:
    name = path.rsplit("/", 1)[1].split(".")[0]
    sweep, index = name.rsplit("-", 1)
    return ({"up-lower": 0, "up-upper": 1}[sweep], int(index))


def build(*, base: Path, source: Path, visibility: Path,
          plan: Path, output: Path, resume: bool = False) -> dict:
    plan = json.loads(plan.read_text())
    if output.exists() and any(output.iterdir()) and not resume:
        raise ValueError(f"Output must be empty: {output}")
    if resume and (output / "summary.json").exists():
        raise ValueError("Completed dataset cannot be resumed")
    marker = output / "build-plan.json"
    if resume and output.exists() and any(output.iterdir()):
        if not marker.exists() or json.loads(marker.read_text()) != plan:
            raise ValueError("Resume plan differs from partial dataset")
    labels = read_jsonl(base / "labels.jsonl")
    frames = read_jsonl(base / "images.jsonl")
    visibility = json.loads(visibility.read_text())
    promotions = {run: split for split, runs in (("train", plan["promote_to_train"]),
                                                 ("validation", plan["promote_to_validation"]))
                  for run in runs}
    if len(promotions) != sum(len(plan[k]) for k in ("promote_to_train", "promote_to_validation")):
        raise ValueError("A run was assigned to multiple splits")
    overrides = plan.get("first_reliable_positive", {})
    for run, first_appearance in plan.get("first_appearance", {}).items():
        reliable = overrides.get(run)
        if reliable is None or sweep_position(first_appearance) > sweep_position(reliable):
            raise ValueError(f"Invalid appearance/reliable boundary for {run}")
        if first_appearance.rsplit("/", 1)[0] != reliable.rsplit("/", 1)[0]:
            raise ValueError(f"Appearance/reliable paths differ for {run}")
    selected = []
    for row in labels:
        run = row["run"]
        if run in overrides:
            position = sweep_position(row["image"])
            reliable = sweep_position(overrides[run])
            appearance = sweep_position(plan.get("first_appearance", {}).get(run, overrides[run]))
            if appearance <= position < reliable or (row["label"] and position < reliable):
                continue  # Ambiguous visible frames are not clear-bed negatives.
            if not row["label"] and position >= reliable:
                raise ValueError(f"Clear label after reliable appearance: {row['image']}")
        selected.append(row)
    existing = {row["image"] for row in selected}
    existing_splits = {row["run"]: row["split"] for row in labels}
    for row in frames:
        run = row["run"]
        if (run not in promotions and run not in overrides) or row["image"] in existing:
            continue
        if not row.get("usable") or row.get("lighting") != "on" or row.get("sweep") not in {"up-lower", "up-upper"}:
            continue
        first = overrides.get(run) or visibility[run]["first_visible_image"]
        if row["image"].rsplit("/", 1)[0] != first.rsplit("/", 1)[0]:
            raise ValueError(f"Visibility path differs for {row['run']}")
        label = int(sweep_position(row["image"]) >= sweep_position(first))
        if not label:
            continue  # Previsible frames are not negative examples.
        selected.append({"image": row["image"], "label": label, "lighting": "on",
                         "physical_plate_id": row["physical_plate_id"], "run": row["run"],
                         "split": promotions.get(run) or existing_splits[run]})
        existing.add(row["image"])
    plate_by_run = {row["run"]: row["physical_plate_id"] for row in (*labels, *frames)}
    for run, first in overrides.items():
        split = promotions.get(run) or existing_splits.get(run)
        if split is None or run not in plate_by_run:
            raise ValueError(f"Override run has no split or plate: {run}")
        folder = (source / first).parent
        for image in sorted((*folder.glob("up-lower-*.jpg"), *folder.glob("up-upper-*.jpg"))):
            relative = image.relative_to(source).as_posix()
            if relative in existing or sweep_position(relative) < sweep_position(first):
                continue
            selected.append({"image": relative, "label": 1, "lighting": "on",
                             "physical_plate_id": plate_by_run[run], "run": run,
                             "split": split})
            existing.add(relative)
    present = {row["run"] for row in selected}
    if set(promotions) - present:
        raise ValueError(f"Missing promoted runs: {set(promotions) - present}")
    run_splits: dict[str, set[str]] = {}
    for row in selected:
        run_splits.setdefault(row["run"], set()).add(row["split"])
    if any(len(splits) != 1 for splits in run_splits.values()):
        raise ValueError("Run leakage across splits")
    output.mkdir(parents=True, exist_ok=resume)
    marker.write_text(json.dumps(plan, sort_keys=True, indent=2) + "\n")
    image_root = output / "images"
    image_root.mkdir(exist_ok=resume)
    width, height = plan["input_size"]
    out_rows, provenance = [], []
    for row in sorted(selected, key=lambda x: (x["split"], x["run"], x["image"])):
        original = source / row["image"]
        if not original.is_file():
            raise FileNotFoundError(original)
        with Image.open(original) as opened:
            image = opened.convert("RGB").resize((width, height), Image.Resampling.BILINEAR)
        names = ["original", *(plan["recipes"] if row["split"] == "train" else ())]
        for name in names:
            relative = Path(name) / row["image"]
            target = image_root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            valid_saved = False
            if resume and target.exists():
                try:
                    with Image.open(target) as saved:
                        saved.load()
                        if saved.size != (width, height):
                            raise ValueError("Wrong image dimensions")
                    valid_saved = True
                except (OSError, ValueError):
                    pass
            if not valid_saved:
                variant = image if name == "original" else transform(
                    image, plan["recipes"][name], seed=recipe_seed(row["image"], name))
                variant.save(target, format="JPEG", quality=92, subsampling=0)
            digest = hashlib.sha256(target.read_bytes()).hexdigest()
            out_rows.append({**row, "image": relative.as_posix(), "source_image": row["image"],
                             "recipe": name, "review_status": "pending" if name != "original" else "source_reviewed"})
            provenance.append({"image": relative.as_posix(), "source_image": row["image"],
                               "recipe": name, "sha256": digest, "split": row["split"],
                               "seed": recipe_seed(row["image"], name)
                               if name in plan["recipes"] and plan["recipes"][name].get("noise_sigma", 0)
                               else None,
                               "label": row["label"], "physical_plate_id": row["physical_plate_id"],
                               "run": row["run"]})
    write_jsonl(output / "labels.jsonl", out_rows)
    write_jsonl(output / "provenance.jsonl", provenance)
    counts = {f"{plate}/{split}/{label}/{recipe}": n for (plate, split, label, recipe), n
              in sorted(Counter((r["physical_plate_id"], r["split"], r["label"], r["recipe"])
                        for r in out_rows).items())}
    summary = {"status": "pending_visual_review", "plan": plan,
               "source_dataset": str(base), "source_images": str(source),
               "source_count": len(selected), "output_count": len(out_rows), "counts": counts}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--visibility", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True,
                        help="Reviewed selection and image-variation plan for this dataset build")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    print(json.dumps(build(**vars(args)), indent=2))


if __name__ == "__main__":
    main()
