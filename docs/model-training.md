# Train a bed-debris model

This guide is for developers training a K2 Plus bed-obstruction classifier. It covers a new run from random weights and a continuation from a saved checkpoint. The printer service is a separate project.

## Before you begin

Use Python 3.12, PyTorch, Torchvision, and Pillow on a workstation. A tested training environment used Python 3.12.16, PyTorch 2.11.0+cu128, Torchvision 0.26.0+cu128, Pillow 12.3.0, CUDA 12.8, and an RTX 5090. Match the PyTorch and Torchvision builds to your GPU when using another system. The scripts use Python paths and work on Linux and Windows.

Download the [K2 Plus Bed Debris Dataset](https://huggingface.co/datasets/carman-spb/k2-plus-bed-debris) as a folder, keeping `images/`, `labels.jsonl`, `provenance.jsonl`, and `manifest.json` together. Verify the download from the repository root:

```sh
python -m training.bed_debris.stage_hf_dataset verify --output DATASET_DIR
```

Replace `DATASET_DIR` with the downloaded dataset folder. The verifier checks every image hash and the label and breakdown manifests. Use only reviewed, light-on rising-bed frames. Keep every frame and variant from one capture run in one split.

## Start a new model from random weights

This command starts a **new** MobileNetV3 Small model from random weights:

```sh
python -m training.bed_debris.train \
  --labels DATASET_DIR/labels.jsonl \
  --image-root DATASET_DIR/images \
  --output OUTPUT_DIR \
  --random-init \
  --architecture mobilenet_v3_small --pooling maximum \
  --image-width 640 --image-height 360 \
  --augmentation-profile none \
  --epochs 24 --batch-size 16 --learning-rate 0.001 \
  --require-cuda --save-all-epochs
```

Replace `OUTPUT_DIR` with a new directory. The code fixes the Python and Torch seed at 17 and writes `epoch-XX.pt`, `best.pt`, and `history.json`. `best.pt` is selected by frame-level validation balanced accuracy and recall. Select a checkpoint for use only after comparing whole rising-bed sweeps; the validation score does not measure alarm timing. The saved color and noise variants are already image files, so `--augmentation-profile none` prevents unrecorded random image changes.

This command reproduces a **training procedure from random initialization** on the published dataset. It does not recreate numerical weights from a different training history. Even with a recorded seed, GPU kernels and package changes can prevent byte-identical weights. Preserve the dataset revision, code revision, package versions, command, and each parent checkpoint when you start a new lineage.

## Continue from a saved checkpoint

A continuation starts from a checkpoint with the same architecture, pooling mode, and image size. Preserve the parent file and its SHA-256 along with the dataset revision and training command. For example:

```sh
python -m training.bed_debris.train \
  --labels DATASET_DIR/labels.jsonl \
  --image-root DATASET_DIR/images \
  --output OUTPUT_DIR \
  --init-checkpoint PARENT_CHECKPOINT \
  --architecture mobilenet_v3_small --pooling maximum \
  --image-width 640 --image-height 360 \
  --augmentation-profile none \
  --epochs 4 --batch-size 16 --learning-rate 0.000005 \
  --require-cuda --save-all-epochs
```

Replace `PARENT_CHECKPOINT` with the saved `.pt` file. The training code starts a new AdamW optimizer for this continuation. Select an epoch by whole-sweep timing and false alarms, rather than assuming that the frame-level `best.pt` is the best deployment candidate. Add reviewed `--targeted-run` options when a specific training run needs extra sampling; record every option and keep those runs out of independent acceptance tests.

The published dataset contains 6,104 labeled images: 5,749 in train and validation, plus 355 held-out test frames. The first 1,172 original frames are 640 × 360, 525 reviewed additions are 1,920 × 1,080, and 52 live additions are 640 × 360. The test frames retain their source resolution. The loader converts each training image to RGB, resizes it to 640 × 360, and applies the channel normalization recorded in the model card. It passes no printer height or plate ID to the model.

## Evaluate a contender

Keep acceptance sweeps in the dataset's separate `test` split, outside training and validation. For every object sweep, report the first partial appearance, first reliable appearance, first pair of scores at or above the threshold, and the time from camera receipt to the confirmed result. A pair before the object appears is a false alarm. For a clear sweep, count two-frame false alarms. Compare candidates on the same sweeps and threshold; 0.75 is one tested K2 Plus setting. See the [test-split guide](acceptance.md) for the complete-sweep command.

For a numbered reviewed capture containing `manifest.jsonl` and `breakdown.json`, save frame scores with:

```sh
python -m training.bed_debris.score_capture \
  --checkpoint CHECKPOINT \
  --capture CAPTURE_DIR \
  --output OUTPUT_JSON \
  --threshold 0.75
```

Replace `CHECKPOINT`, `CAPTURE_DIR`, and `OUTPUT_JSON` with local paths. Inspect the full frames around every first alarm; a score alone cannot show which object caused it. The [architecture guide](architecture.md#evaluation-contract) defines the two-frame alarm and acceptance criteria.

Before proposing deployment, validate ONNX or NCNN output against the PyTorch checkpoint on the same frames, then measure load time, inference time, CPU, and peak memory on the printer while Klipper runs. Test the service stop behavior separately. Keep the deployed checkpoint available for rollback.

## Prepare the next training version

1. Save the full light-on rising sweep and identify its physical plate. Mark first partial and first reliable appearance from the images.
2. Assign the **whole run** to training or acceptance. Exclude ambiguous boundary frames from training labels. Do not move a run into training while continuing to count it as an untouched acceptance case.
3. Save any color or noise variants as files, record their settings and source hashes, and review low-contrast objects after each transform. Keep all variants with their source run.
4. Record the dataset revision and labels hash, starting checkpoint hash or `--random-init`, exact command, package versions, seed, and every saved epoch.
5. Compare the candidate with the deployed model on untouched object and clear sweeps. Record first appearance, first reliable frame, confirmed pair, elapsed time, and any false alarm in one table.
