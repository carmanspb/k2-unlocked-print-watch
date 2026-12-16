# Bed-debris training

Use these tools to train and evaluate a K2 Plus model that scores each rising-bed camera frame for an obstruction. The model receives no plate ID, printer height, or object category. See the [architecture](../../docs/architecture.md) for the alarm contract.

## Get the dataset

Download [K2 Plus Bed Debris Dataset](https://huggingface.co/datasets/carman-spb/k2-plus-bed-debris) to a local folder. Keep its `images/`, `labels.jsonl`, `provenance.jsonl`, `plate-registry.json`, and `manifest.json` together. The dataset is CC BY-SA 4.0; see its card for attribution and use terms.

Verify the downloaded folder from the repository root:

```sh
python -m training.bed_debris.stage_hf_dataset verify \
  --output DATASET_DIR
```

Replace `DATASET_DIR` with the path to the downloaded dataset folder. The verifier checks the published metadata and image count. See [dataset design](../../docs/dataset.md) before changing splits or labels.

## Train

Install a matching PyTorch and Torchvision build for your workstation, plus Pillow and ONNX. See [development](../../docs/development.md) for the environment and command options. The following command trains from the published labels and saved image variations without extra random color or geometric changes:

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

Replace `OUTPUT_DIR` with a new local directory. Training writes `best.pt` and `history.json` there. This starts a new training run. Record the dataset and code revisions, seed, package versions, and all selected checkpoints to make the result traceable.

`--random-init` starts from random weights; it is the default without `--init-checkpoint`. The two options cannot be combined. See the [model training guide](../../docs/model-training.md) for checkpoint continuation and reproducibility requirements.

## Evaluate and export

Use `evaluate_test_dataset.py` with a dataset revision that has a `test` split to measure missed runs, clear-run false alarms, and the first pair of consecutive threshold crossings. The validation split is not a substitute for complete-sweep evaluation. See the [acceptance guide](../../docs/acceptance.md) and [evaluation contract](../../docs/architecture.md#evaluation-contract).

Export a trained checkpoint to ONNX with:

```sh
python -m training.bed_debris.export_onnx \
  --checkpoint OUTPUT_DIR/best.pt \
  --output OUTPUT_DIR/obstruction.onnx
```

The exporter writes `obstruction_logit`. Apply a sigmoid to obtain the obstruction probability. Validate the export on the same frames as the checkpoint and measure it on the printer before any service integration.
