# Failed-print MobileNetV4 research

This path is independent of `training/bed_debris`. No model is released or proposed for the printer service until source rights, sequence-level evaluation, and K2 Pro/K2 Plus transfer measurements are complete.

## Input contract

The K2 runtime input is the entire 16:9 chamber JPEG frame at 640×360. Training sources may have slightly different full-frame aspect ratios (the reviewed Bambu frames are 1760×1080). Apply EXIF orientation, decode RGB, bilinearly resize the **whole frame** to 640×360 without cropping, divide uint8 values by 255, and normalize RGB with ImageNet mean `(0.485, 0.456, 0.406)` and standard deviation `(0.229, 0.224, 0.225)`. Accept source aspect ratios from 1.5 to 2.05, matching the research run. SKZ Nozzle is explicitly blocked from training and candidate scoring. Training only adds random brightness, contrast, and color factors in `[0.8, 1.2]` plus optional horizontal mirroring; it never crops. These changes cannot replace real chamber-camera diversity. Independent logits are ordered as the selected `--classes` list, drawn from `spaghetti`, `detachment`, `stringing`, `under_extrusion`; apply sigmoid to obtain probabilities. The default is spaghetti only. A class is eligible only when both train and validation have reviewed positive and negative examples. The notification rule in evaluation requires three consecutive frames above the selected class threshold; calibration and threshold selection must use validation sequences only.

## Intake JSONL

Each line must contain an absolute image path outside Git, `source`, `contributor`, `printer`, `camera`, `sequence`, `labels` with all four class names mapped to `1`, `0`, or `null`, `license_ok`, and optionally `split`, `timestamp_s`, `onset_s`. Use `null` when a class has not been reviewed. An empty detection annotation is **not** a negative label. Convert boxes to positives only after visually checking class meaning and annotation completeness. Confirm harmless fine strings separately from spaghetti. A negative requires an explicit whole-image review. Keep all frames from one print in a single sequence. Reserve K2 Pro and K2 Plus sequences as held-out test groups; do not use them to tune thresholds.

For SKZ Platform, `python -m training.failed_print.intake_yolo --images-dir /data/skz/images/train --labels-dir /data/skz/labels/train --source skz_platform --contributor SKZ --printer unknown --camera skz-platform --output /data/skz/review.jsonl` creates review candidates. Its default grouping uses the broad `Profile_...` prefix because the hash in SKZ filenames changes per image; this is conservative and does not establish true print or printer identity. It never infers a negative from an absent box. `--accept-class spaghetti` promotes that box class to a provisional positive only after the annotation convention has been reviewed; ambiguous stringing still requires per-image review. Do not set `license_ok` on SKZ rows for releasable training.

The `split` command connects all sequences with a shared printer, camera, or contributor before assigning a split. Explicit `split` values are respected, and conflicting assignments are rejected. The audit reports exact SHA-256 duplicates and identical perceptual-hash candidates; review and resolve these before training. The current perceptual check is a triage signal, not proof of duplication. Recheck near duplicates with a stronger image review before release.

## Commands

Run from the repository root with dependencies in `requirements.txt`. All manifests, labels, predictions, and checkpoints stay outside Git.

```sh
python -m training.failed_print.pipeline audit /data/failed-print/labels.jsonl /data/failed-print/audit.json
python -m training.failed_print.pipeline split /data/failed-print/labels.jsonl /data/failed-print/split.jsonl
python -m training.failed_print.pipeline train /data/failed-print/split.jsonl /data/failed-print/head --stage head --classes spaghetti --epochs 8 --batch 8 --lr 0.001 --release
python -m training.failed_print.pipeline train /data/failed-print/split.jsonl /data/failed-print/finetune --stage finetune --classes spaghetti --initial /data/failed-print/head/best.pt --epochs 8 --batch 4 --lr 0.00001 --release
python -m training.failed_print.pipeline predict /data/failed-print/split.jsonl /data/failed-print/head/best.pt /data/failed-print/test-predictions.jsonl --split test
python -m training.failed_print.pipeline evaluate /data/failed-print/test-predictions.jsonl /data/failed-print/test-report.json --threshold 0.5 --consecutive 3
python -m training.failed_print.pipeline export /data/failed-print/head/best.pt /data/failed-print/model.onnx --validation-image /data/failed-print/reviewed-frame.jpg
```

Use a separate manifest and output directory without `--release` for SKZ Platform research experiments. `--research-shared-identities` permits a profile-group train/validation split when SKZ does not provide independent printer/contributor identity. Such a run is exploratory only and cannot be used to claim unseen-printer performance or as the starting checkpoint for releasable weights. Never initialize a releasable model from an SKZ-trained checkpoint. Preserve the Apache-2.0 checkpoint notice, exact Hugging Face revision, data revisions, reviewer decisions, and license attributions alongside any candidate artifact. The export command checks numerical agreement with PyTorch at 640×360; it does not establish printer-side speed or memory. Measure model-only CPU time, runner peak memory, and full Print Watch service memory separately on K2 Pro and K2 Plus before deployment.

`train --pooling avg` retains the original global-average image head. `train --pooling logsumexp` applies the same classifier at each spatial feature location, then computes normalized LogSumExp over all locations with temperature 2.0. Both use the full 640×360 frame, the same pinned Apache checkpoint, and a zero-initialized new head. BatchNorm running statistics are frozen during backbone fine-tuning. The pooling mode is recorded in checkpoints and export metadata, and a fine-tune stage must match its head checkpoint. `python training/failed_print/run_pool_ablation.py MANIFEST OUTPUT_DIR` runs both modes with an identical research configuration; all outputs must stay outside Git. Its validation and test reports remain exploratory if the manifest has shared printer identities.

See [the exploratory mixed-source experiment](EXPERIMENT.md) for actual results, limitations, and the deployment recommendation.

## Binary visible-failure research

The optional `visible_failure` label is a research target alongside the four
specific labels. Older manifests may omit it; omission means unknown, not
healthy. `make_visible_failure_manifest.py` derives a positive from a reviewed
spaghetti or detachment positive, a negative only when **both** are reviewed
negative, and drops all other rows. This prevents an absent annotation from
becoming a healthy example. `run_visible_failure_research.py SOURCE_MANIFEST
OUTPUT_DIR` performs the derivation, source-balanced frozen-head baseline,
fine-tuning, evaluation, and export. It is research-only when fed SKZ Platform
or EmptyDeck data. All manifests and artifacts remain outside Git. Its
source-balanced sampler gives equal expected mass to positive and negative
classes, then equally distributes each class across its source datasets.
The held-out K2 clip is scored separately after training. Results and artifact
hashes are recorded in `EXPERIMENT.md` and the outside-Git research report.
