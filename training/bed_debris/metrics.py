"""Alarm metrics shared by validation and held-out evaluation."""

from __future__ import annotations

from datetime import datetime


def require_plate_controls(labels: list[dict]) -> None:
    """Reject a split that teaches the model a plate means obstruction."""
    by_plate: dict[str, set[int]] = {}
    for row in labels:
        if row["split"] != "train" or row.get("lighting") == "off":
            continue
        plate = row["physical_plate_id"]
        by_plate.setdefault(plate, set()).add(int(row["label"]))
    unmatched = [plate for plate, classes in by_plate.items() if 1 in classes and 0 not in classes]
    if unmatched:
        raise ValueError(f"Training plates lack clear examples: {', '.join(sorted(unmatched))}")


def confusion(scores: list[float], labels: list[int], threshold: float = 0.5) -> dict:
    if len(scores) != len(labels):
        raise ValueError("Scores and labels must have the same length")
    tp = sum(score >= threshold and label == 1 for score, label in zip(scores, labels))
    tn = sum(score < threshold and label == 0 for score, label in zip(scores, labels))
    fp = sum(score >= threshold and label == 0 for score, label in zip(scores, labels))
    fn = sum(score < threshold and label == 1 for score, label in zip(scores, labels))
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    return {"tp": tp, "tn": tn, "fp": fp, "fn": fn,
            "recall": recall, "specificity": specificity,
            "balanced_accuracy": (recall + specificity) / 2}


def consecutive_confirmations(frames: list[dict], threshold: float) -> list[tuple[int, int]]:
    """Return adjacent alarm-frame indices; the second index confirms an alarm."""
    return [(i - 1, i) for i in range(1, len(frames))
            if frames[i - 1]["score"] >= threshold and frames[i]["score"] >= threshold]


def score_run(run: dict, frames: list[dict], threshold: float,
              visibility: dict | None = None) -> dict:
    """Score light-on rising frames within a reviewed visible and safe window."""
    frames = [frame for frame in frames
              if frame.get("lighting") != "off" and
              ("sweep" not in frame or frame["sweep"].startswith("up-"))]
    if not frames:
        raise ValueError(f'Run has no light-on rising frames: {run["run"]}')
    alarms = [i for i, frame in enumerate(frames) if frame["score"] >= threshold]
    confirmations = consecutive_confirmations(frames, threshold)
    expected = bool(run["expected_alarm_during_sweep"])
    report = {
        "run": run["run"], "capture_plate": run["plate"],
        "physical_plate_id": run["physical_plate_id"],
        "expected_alarm": expected, "any_alarm_seen": bool(alarms),
        "any_alarm_correct": bool(alarms) == expected,
        "runtime_alarm_seen": bool(alarms),
        "light_on_frames": len(frames),
        "frames_scored": len(frames), "max_score": max(x["score"] for x in frames),
        "timely_correct": None, "first_alarm_after_visible_s": None,
        "pre_visible_alarm_count": None,
        "ascent_alarm_after_visible_seen": None,
        "first_ascent_alarm_after_visible_s": None,
        "confirmed_alarm_seen": bool(confirmations),
        "first_confirmed_image": frames[confirmations[0][1]]["image"] if confirmations else None,
        "confirmed_alarm_after_visible_seen": None,
        "first_confirmed_alarm_after_visible_s": None,
        "pre_visible_confirmation_count": None,
        "confirmed_timely_correct": None,
    }
    if not expected:
        report["timely_correct"] = not alarms
        report["confirmed_timely_correct"] = not confirmations
        report["confirmed_false_alarm_pairs"] = len(confirmations)
        report["runtime_false_alarm_frames"] = len(alarms)
        report["false_alarm_frames"] = len(alarms)
        return report
    if visibility is None:
        return report
    images = [frame["image"] for frame in frames]
    try:
        first = images.index(visibility["first_visible_image"])
    except (KeyError, ValueError) as error:
        raise ValueError(f'Invalid visibility window for {run["run"]}') from error
    report["pre_visible_alarm_count"] = sum(i < first for i in alarms)
    report["pre_visible_confirmation_count"] = sum(second < first for _, second in confirmations)
    report["first_visible_image"] = images[first]
    after_visible = [i for i in alarms if i >= first]
    report["alarm_after_visible_seen"] = bool(after_visible)
    if after_visible:
        start = datetime.fromisoformat(frames[first]["captured_utc"])
        detected = datetime.fromisoformat(frames[after_visible[0]]["captured_utc"])
        report["first_alarm_after_visible_s"] = (detected - start).total_seconds()
    confirmed_after_visible = [(start, end) for start, end in confirmations if start >= first]
    report["confirmed_alarm_after_visible_seen"] = bool(confirmed_after_visible)
    if confirmed_after_visible:
        start = datetime.fromisoformat(frames[first]["captured_utc"])
        detected = datetime.fromisoformat(frames[confirmed_after_visible[0][1]]["captured_utc"])
        report["first_confirmed_alarm_after_visible_s"] = (detected - start).total_seconds()
        report["first_confirmed_alarm_after_visible_image"] = images[confirmed_after_visible[0][1]]
    if all("sweep" in frame for frame in frames):
        ascent = [i for i in after_visible if frames[i]["sweep"].startswith("up-")]
        report["ascent_alarm_after_visible_seen"] = bool(ascent)
        if ascent:
            start = datetime.fromisoformat(frames[first]["captured_utc"])
            detected = datetime.fromisoformat(frames[ascent[0]]["captured_utc"])
            report["first_ascent_alarm_after_visible_s"] = (detected - start).total_seconds()
    if "last_safe_image" in visibility:
        try:
            last = images.index(visibility["last_safe_image"])
        except ValueError as error:
            raise ValueError(f'Invalid safe window for {run["run"]}') from error
        if first > last:
            raise ValueError(f'Visibility window is reversed for {run["run"]}')
        report["last_safe_image"] = images[last]
        if "sweep" in frames[last] and not frames[last]["sweep"].startswith("up-"):
            raise ValueError(f'Last safe frame must be on ascent for {run["run"]}')
        report["timely_correct"] = any(first <= i <= last for i in alarms)
        report["confirmed_timely_correct"] = any(
            first <= start and end <= last for start, end in confirmations)
    return report
