"""Score complete held-out sweeps for missed obstruction and false alarm runs."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image

from training.bed_debris.dataset import IMAGE_HEIGHT, IMAGE_WIDTH, image_transform
from training.bed_debris.model import create_model
from training.bed_debris.metrics import score_run


def score_sweep(model, transform, rows: list[dict], image_root: Path, device) -> list[dict]:
    scores = []
    with torch.inference_mode():
        for row in sorted(rows, key=lambda item: item["captured_utc"]):
            with Image.open(image_root / row["image"]) as image:
                tensor = transform(image.convert("RGB")).unsqueeze(0).to(device)
            scores.append({"image": row["image"], "captured_utc": row["captured_utc"],
                           "sweep": row["sweep"],
                           "score": torch.sigmoid(model(tensor)).item()})
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--thresholds", type=float, nargs="+",
                        help="Evaluate the same scored frames at multiple alarm thresholds")
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--visibility", type=Path,
                        help="Reviewed per-run first-visible image and optional last-safe image")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = create_model(pretrained=False, pooling=checkpoint.get("pooling", "average"),
                         architecture=checkpoint.get("architecture", "mobilenet_v3_small"))
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device).eval()
    rows = [json.loads(line) for line in args.index.read_text().splitlines()]
    runs = [json.loads(line) for line in args.runs.read_text().splitlines()]
    visibility = json.loads(args.visibility.read_text()) if args.visibility else {}
    groups = defaultdict(list)
    for row in rows:
        if (row["split"] == args.split and row["usable"]
                and row.get("lighting") != "off"):
            groups[(row["kind"], row["plate"], row["run"])].append(row)
    transform = image_transform(training=False,
                                image_size=tuple(checkpoint.get("image_size", (IMAGE_WIDTH, IMAGE_HEIGHT))))
    scored_runs = []
    for run in runs:
        if run["split"] != args.split:
            continue
        key = (run["kind"], run["plate"], run["run"])
        scores = score_sweep(model, transform, groups[key], args.image_root, device)
        window = visibility.get(run["run"])
        if args.visibility and run["expected_alarm_during_sweep"] and window is None:
            raise ValueError(f'Missing visibility window for {run["run"]}')
        scored_runs.append((run, scores, window))
    thresholds = args.thresholds if args.thresholds is not None else [args.threshold]
    if any(not 0.0 < threshold < 1.0 for threshold in thresholds):
        parser.error("alarm thresholds must be between 0 and 1")
    results = []
    for threshold in thresholds:
        reports = []
        for run, scores, window in scored_runs:
            report = score_run(run, scores, threshold, window)
            report["frame_scores"] = scores
            reports.append(report)
        result = {"threshold": threshold, "split": args.split, "runs": reports,
              "confirmed_clear_correct_runs": sum(
                  report["confirmed_timely_correct"] is True for report in reports
                  if not report["expected_alarm"]),
              "confirmed_obstructed_after_visible_runs": sum(
                  report["confirmed_alarm_after_visible_seen"] is True for report in reports
                  if report["expected_alarm"]),
              "pre_visible_false_confirmation_runs": sum(
                  (report["pre_visible_confirmation_count"] or 0) > 0 for report in reports
                  if report["expected_alarm"]),
              "confirmed_timely_correct_runs": sum(
                  report["confirmed_timely_correct"] is True for report in reports),
              "any_alarm_correct_runs": sum(report["any_alarm_correct"] for report in reports),
              "clear_ascent_correct_runs": sum(
                  report["timely_correct"] is True for report in reports
                  if not report["expected_alarm"]),
              "clear_capture_runs": sum(not report["expected_alarm"] for report in reports),
              "obstructed_runs_alarm_on_ascent": sum(
                  report["runtime_alarm_seen"] for report in reports
                  if report["expected_alarm"]),
              "obstructed_capture_runs": sum(report["expected_alarm"] for report in reports),
              "obstructed_runs_with_ascent_alarm": sum(
                  report["ascent_alarm_after_visible_seen"] is True for report in reports),
              "obstructed_runs_with_ascent_review": sum(
                  report["ascent_alarm_after_visible_seen"] is not None for report in reports),
              "timely_correct_runs": sum(report["timely_correct"] is True for report in reports),
              "timely_evaluable_runs": sum(report["timely_correct"] is not None for report in reports),
              "obstructed_timely_correct_runs": sum(
                  report["timely_correct"] is True for report in reports
                  if report["expected_alarm"]),
              "obstructed_timely_evaluable_runs": sum(
                  report["timely_correct"] is not None for report in reports
                  if report["expected_alarm"]),
              "total_runs": len(reports)}
        results.append(result)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results if args.thresholds is not None else results[0],
                                      indent=2) + "\n")
    for result in results:
        print(f"threshold={result['threshold']:.2f}: "
              f"{result['confirmed_obstructed_after_visible_runs']}/"
              f"{result['obstructed_capture_runs']} obstructed runs confirmed; "
              f"{result['confirmed_clear_correct_runs']}/"
              f"{result['clear_capture_runs']} clear runs stayed unconfirmed; "
              f"{result['pre_visible_false_confirmation_runs']} pre-visible false-confirmation runs")


if __name__ == "__main__":
    main()
