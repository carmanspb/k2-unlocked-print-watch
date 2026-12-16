"""Sampling weights for a controlled compromise between frequency and plate balance."""

from collections import Counter
from pathlib import Path
import re


def blended_plate_weights(rows: list[dict], strength: float) -> list[float]:
    """Return mean-one weights; 0 follows frame counts and 1 balances plate/class/run."""
    if not 0.0 <= strength <= 1.0:
        raise ValueError("Plate balance strength must be between 0 and 1")
    if not rows:
        raise ValueError("Cannot weight an empty dataset")
    run_counts = Counter((int(row["label"]), row["physical_plate_id"], row["run"])
                         for row in rows)
    plate_counts = Counter((label, plate) for label, plate, _ in run_counts)
    class_plates = Counter(label for label, _ in plate_counts)
    balanced = [1 / (class_plates[int(row["label"])] *
                     plate_counts[(int(row["label"]), row["physical_plate_id"])] *
                     run_counts[(int(row["label"]), row["physical_plate_id"], row["run"])])
                for row in rows]
    scale = len(rows) / sum(balanced)
    return [(1 - strength) + strength * value * scale for value in balanced]


def focused_frame_weights(rows: list[dict], *, early_frames: int,
                          early_boost: float, reflective_clear_boost: float,
                          reflective_plates: set[str]) -> list[float]:
    """Emphasize hard frames while preserving each class's total sampling mass."""
    if not rows or early_frames < 1 or early_boost < 1 or reflective_clear_boost < 1:
        raise ValueError("Focused sampling needs rows and positive boost settings")

    def capture_key(source: str):
        name = Path(source).name
        match = re.search(r"(\d+)(?=\.[^.]+$)", name)
        sweep = 0 if "up-lower" in name else 1 if "up-upper" in name else 2
        return sweep, int(match.group(1)) if match else -1, source

    positive_sources: dict[tuple[str, str], set[str]] = {}
    for row in rows:
        if int(row["label"]):
            key = (row["physical_plate_id"], row["run"])
            positive_sources.setdefault(key, set()).add(
                row.get("source_image", row["image"]))
    early = {key: set(sorted(sources, key=capture_key)[:early_frames])
             for key, sources in positive_sources.items()}

    weights = []
    for row in rows:
        label = int(row["label"])
        key = (row["physical_plate_id"], row["run"])
        source = row.get("source_image", row["image"])
        if label and source in early[key]:
            weights.append(early_boost)
        elif not label and row["physical_plate_id"] in reflective_plates:
            weights.append(reflective_clear_boost)
        else:
            weights.append(1.0)
    counts = Counter(int(row["label"]) for row in rows)
    totals = {label: sum(weight for weight, row in zip(weights, rows)
                         if int(row["label"]) == label) for label in counts}
    return [weight * counts[int(row["label"])] / totals[int(row["label"])]
            for weight, row in zip(weights, rows)]


def targeted_run_weights(rows: list[dict], *, target_plates: set[str],
                         target_runs: set[str] | None = None,
                         run_boost: float, early_boost: float,
                         early_frames: int) -> list[float]:
    """Balance runs and classes, then emphasize selected plates or capture runs."""
    target_runs = target_runs or set()
    if not rows or not (target_plates or target_runs) or run_boost < 1 or early_boost < 1 or early_frames < 1:
        raise ValueError("Targeted sampling needs rows, plates or runs, and boosts >= 1")
    run_counts = Counter((int(row["label"]), row["physical_plate_id"], row["run"])
                         for row in rows)
    class_runs = Counter(label for label, _, _ in run_counts)

    def source_key(source: str):
        name = Path(source).name
        match = re.search(r"(\d+)(?=\.[^.]+$)", name)
        sweep = 0 if "up-lower" in name else 1 if "up-upper" in name else 2
        return sweep, int(match.group(1)) if match else -1, source

    positive_sources: dict[tuple[str, str], set[str]] = {}
    for row in rows:
        run_id = f'{row["physical_plate_id"]}/{row["run"]}'
        if int(row["label"]) and (row["physical_plate_id"] in target_plates
                                  or run_id in target_runs):
            key = (row["physical_plate_id"], row["run"])
            positive_sources.setdefault(key, set()).add(row.get("source_image", row["image"]))
    early = {key: set(sorted(sources, key=source_key)[:early_frames])
             for key, sources in positive_sources.items()}

    weights = []
    for row in rows:
        label, plate, run = int(row["label"]), row["physical_plate_id"], row["run"]
        weight = 1 / (class_runs[label] * run_counts[(label, plate, run)])
        if plate in target_plates or f"{plate}/{run}" in target_runs:
            weight *= run_boost
            if label and row.get("source_image", row["image"]) in early[(plate, run)]:
                weight *= early_boost
        weights.append(weight)
    totals = {label: sum(weight for weight, row in zip(weights, rows)
                         if int(row["label"]) == label) for label in class_runs}
    return [weight / totals[int(row["label"])] for weight, row in zip(weights, rows)]
