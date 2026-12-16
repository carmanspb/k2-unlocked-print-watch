# Evaluate a bed-debris model on complete sweeps

Use the dataset's `test` split to compare a trained K2 Plus model across complete, light-on, rising-bed sweeps. The script reports the first partial and reliable appearance, the first two-frame alarm, and its delay for each run and threshold. It also reports confirmed false alarms on clear runs.

## Before you begin

Download the [K2 Plus bed debris dataset](https://huggingface.co/datasets/carman-spb/k2-plus-bed-debris) with its `images/`, `labels.jsonl`, `manifest.json`, and per-run breakdowns. Use a dataset revision that has a `test` split. Keep each run's frames in their original order. Install the PyTorch, Torchvision, and Pillow versions appropriate for your training machine.

Verify the files from the repository root:

```sh
python -m training.bed_debris.stage_hf_dataset verify --output DATASET_DIR
```

`DATASET_DIR` is the downloaded dataset folder. Verification checks file hashes, split counts, and reviewed frame breakdowns.

## Score the test split

Run the selected checkpoint against every test sweep at the same thresholds:

```sh
python -m training.bed_debris.evaluate_test_dataset \
  --dataset DATASET_DIR \
  --checkpoint models/bed_debris/k2-plus-bed-debris.pt \
  --thresholds 0.60 0.70 0.75 0.80 0.90 \
  --output-json artifacts/bed_debris/test-scores.json \
  --output-md artifacts/bed_debris/test-summary.md
```

The JSON includes every frame score. The Markdown file puts first appearance, first reliable appearance, confirmed alarm pair, and delay in one table. A pair that starts before first appearance is not credited as object detection. Any confirmed pair on a clear run is a false alarm. Seconds are reported only when capture timestamps exist; frame delays are always reported.

Inspect the full images around each alarm. A two-frame pair on a chamber wall or plate scratch is still a false alarm even if an object appears later in that run. The test split is a reusable regression set: repeated model and threshold selection against it makes it less independent. Use fresh, unseen sweeps for a final acceptance claim.

## Add a run to future training

Move all frames of a run together when changing its split. Keep its variants with their source frames, update labels and provenance, and replace it in the test split with a different held-out run. Publish the revised dataset as a new Hugging Face revision and record that revision with the new model. A run cannot count as both training and independent test evidence for the same model.
