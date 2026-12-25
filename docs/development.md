# Development

## Environment

Use Python 3.11 or newer. Install a matching `torch` and `torchvision` build using the [official selector](https://pytorch.org/get-started/locally/) for the workstation GPU, then install Pillow and ONNX in the same environment. These tools also use Python standard-library modules. The training scripts use standard Python path handling and run on Linux or Windows. Training runs on a workstation; printer hardware is for inference only.

## Dataset

After obtaining the dataset folder, verify it before use:

```sh
python -m training.bed_debris.stage_hf_dataset verify --output path/to/k2-plus-bed-debris
```

The expected layout is `images/`, `labels.jsonl`, `provenance.jsonl`, `plate-registry.json`, and `manifest.json`. Image folders contain the capture group, canonical plate ID and name, sequential `frame-0001.jpg` names, and a `breakdown.json`. They contain no dates. Download the folder from the [published dataset](https://huggingface.co/datasets/carman-spb/k2-plus-bed-debris). To stage the same layout from a local reviewed dataset:

```sh
python -m training.bed_debris.stage_hf_dataset stage --source path/to/reviewed-dataset --output path/to/new-staging-folder
```

See [dataset design](dataset.md) for the label meaning, grouping, variants, and limitations. For new camera data, follow the [capture protocol](dataset-capture.md) and review visibility boundaries before adding labels.

## Adding new obstruction cases

Treat a rising-bed capture as one indivisible run. Keep its original frames and
record the plate, lighting, object placement, and frame order. Record both the
first frame where an object can be discerned and the first frame where it is
reliably visible. Label frames before first appearance as clear and reliably
visible frames as obstructed. Exclude uncertain boundary frames from training;
do not label a faint, possibly visible object as clear. Review the full frames
around each boundary before making labels.

Assign whole runs to training or held-out evaluation before making color or
noise variants. Frames and variants from one run must stay in the same split.
Keep existing acceptance runs untouched unless they are explicitly promoted
to training; then remove the entire run from every acceptance result and keep
other untouched runs for comparison. Do not add unreviewed dark captures or
random warps. Save controlled variants and their exact settings, then inspect
low-contrast objects on every affected plate.

Record source dataset hashes, the split manifest, training command, random
seed, checkpoint parent, and checkpoint hash for each candidate. A model
initialized with `--random-init` and one continued from a checkpoint have
different lineage; preserve every parent checkpoint needed to verify it.
Compare candidates on the same untouched sweeps at the same thresholds. For
each run report first visible frame, first reliable frame, first pair of
consecutive above-threshold scores, elapsed time, and whether that alarm was
caused by the object. Report clear-bed false alarms per run and per frame.
Keep the released model until a candidate meets or improves its timing and
reliability on the whole held-out set and passes export and printer resource
checks.

## Train and evaluate

For a full random-initialized recipe and the checkpoint continuation see [Train a bed-debris model](model-training.md). The commands below show the generic entry points.

The generic training entry point accepts a reviewed labels file and image root:

```sh
python -m training.bed_debris.train --labels path/to/k2-plus-bed-debris/labels.jsonl --image-root path/to/k2-plus-bed-debris/images --output path/to/new-model --random-init --architecture mobilenet_v3_small --pooling maximum --image-width 640 --image-height 360 --augmentation-profile none --require-cuda
python -m unittest discover -s tests
```

This trains a new model using the public dataset. Its saved variants are optional training examples; use `--augmentation-profile none` to avoid adding unrecorded random color or warp changes. Model-specific checkpoints and experiment settings are separate from the dataset. Evaluate whole held-out sweeps with `training.bed_debris.evaluate_sweeps` and compare thresholds with two consecutive scores at or above threshold. The frame-level `evaluate` command is only a smoke test and does not measure a run's alarm time.

For a newly captured run containing `manifest.jsonl` and a reviewed
`breakdown.json`, use `training.bed_debris.score_capture` with `--checkpoint`,
`--capture`, `--output`, and `--threshold`. It saves every frame score, the
first two-frame confirmation, any confirmation before first appearance, and
the first confirmation after appearance. A pre-appearance confirmation must
not be credited as early object detection. Score the same run with each
candidate before changing its training assignment.

For an existing checkpoint with a reviewed plate-specific gap, `--targeted-plate`
can be repeated for the affected plate IDs. It balances clear and obstructed
training runs, then increases sampling of those plates and their earliest
positive frames. Set `--targeted-run-boost`, `--targeted-early-boost`, and
`--targeted-early-frames` explicitly in the recorded command. Use
`--save-all-epochs` when the best validation epoch may differ from the best
alarm-timing epoch. Do not add the run used to judge improvement to this
training set; if a run is promoted for training, replace it with a new
independent acceptance run.
Use `--targeted-run plate-ID/run-name` when only one reviewed capture needs
extra sampling; this keeps other runs on that plate at their ordinary weights.

For an export experiment:

```sh
python -m training.bed_debris.export_onnx --checkpoint path/to/new-model/best.pt --output path/to/new-model/obstruction.onnx
```

## Reproduce the bed-debris CI build

Use Python 3.12 and the exact CPU tool versions in
[the export action](../.github/actions/bed-debris-export/action.yml). From a clean
checkout, run:

```sh
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.15.0+cpu' 'torchvision==0.29.2+cpu'
python -m pip install 'pnnx==20261020' 'ncnn==1.0.20261020' 'Pillow==13.0.0' 'numpy==2.5.4'
for suite in test_ci_fixtures.py test_guarded_model.py test_spatial_model.py test_export_references.py; do
  python -m unittest discover -s tests -p "$suite"
done
python -m training.bed_debris.export_ncnn --output dist/bed-debris
```

The output directory must not already exist. The exporter verifies the checkpoint
and fixture hashes, compares the fresh NCNN export with PyTorch and stored
references, and checks two-frame alarm timing. Native-runner references remain
part of qualification. `model-manifest.json` records the checkpoint, fixture,
toolchain and actual exported asset hashes. The release preparation action uses
this same exporter and packages the four files in `dist/bed-debris`.

After a model change, also replay the complete archived regression corpus against
the actual CI artifact. This larger private replay is separate from the portable
CI fixture archive. Compare both individual errors and first confirmed alarms;
retaining a binary decision alone does not establish unchanged alarm timing.
