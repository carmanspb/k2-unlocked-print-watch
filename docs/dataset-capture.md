# K2 Plus bed capture protocol

Use this protocol to collect a reviewed K2 Plus rising-bed sweep. Capture requires an idle, homed printer, a parked toolhead, and a build plate registered in the [published dataset](https://huggingface.co/datasets/carman-spb/k2-plus-bed-debris).

Give each physical build plate a stable ID. Use the **same ID** when capturing
that plate clear and with debris. Capture folder numbers are not physical plate
IDs. Record each physical plate surface, color, and side separately.

| ID | Verified plate name |
| --- | --- |
| `plate-01` | Creality Textured PEI |
| `plate-02` | Worn BIQU CryoGrip Pro |
| `plate-03` | BIQU CryoGrip Pro |
| `plate-04` | Dark Reflective PEY |
| `plate-05` | Orange Reflective PEO |

Use the [plate registry in the published dataset](https://huggingface.co/datasets/carman-spb/k2-plus-bed-debris/blob/main/plate-registry.json) for capture metadata and dataset labels. Plate-02 and plate-03 are separate physical plates
of the same type; wear is why they have separate IDs. A new plate or a different
surface side needs a new ID. For public dataset folders, use the registry's
`folder` value; do not use dates or provisional capture plate numbers. The
capture command refuses an ID absent from the registry and records its name
in the capture metadata.

For each plate, collect clean sweeps at least twice: one to use as a reference
or training run, and another held out for false-alarm testing. Capture debris
on that same plate in varied positions, colors, sizes, and heights. Include
thin strands and tall unfinished prints. Keep complete sweeps together when
assigning train, validation, and test splits. Do not choose alarm thresholds
using test sweeps.

The capture tool records only the rising bed with the chamber light on.
The capture tool records motion coordinates only to audit capture and timing;
the model identifies an obstruction from camera frames without a Z input.
The bed-obstruction model loads for the upward check and unloads afterward.
Historical light-off descent frames stay in the raw capture folders but are
excluded from training, packaged model data, and evaluation. Light-on image
augmentation supplies lighting variation during training.
Before running it, remove any debris for a clear run, ensure the printer is
idle and homed, park the toolhead outside the camera's bed view, and put the
bed at the bottom. The command refuses to overwrite an existing run.

```sh
python -m training.bed_debris.capture_sweep \
  --printer-url http://PRINTER_HOST \
  --output NEW_RUN_DIR \
  --physical-plate-id plate-01 \
  --plate-registry DATASET_DIR/plate-registry.json \
  --condition clear \
  --park-x 175 --park-y 340
```

Replace `PRINTER_HOST` with the printer's host name or IP address, `NEW_RUN_DIR` with a new local folder, and `DATASET_DIR` with the downloaded dataset path. Check the actual park coordinates and motion range before capture. The
defaults match the K2 Plus collection setup; pass `--bottom`,
`--transition`, and `--top` if that setup changes. Use a new output folder and
`--condition obstructed` for a debris run. Each run contains one rising-bed
`frame-0001.jpg` sequence, `capture.json`, `manifest.jsonl`, and
`breakdown.json`. The manifest retains the two motion stages for audit; the
image filenames no longer restart at the speed transition. The breakdown's
first appearance is pending for an obstructed run until a reviewer marks it.
Review visibility before labeling: an obstructed run can contain frames where
the object is not yet visible. For a clear run, first appearance stays null.

For a verified clear run, add it to an unpacked metadata directory:

```sh
python -m training.bed_debris.ingest_clear_capture \
  --source path/to/dataset \
  --capture NEW_RUN_DIR \
  --image-root path/to/capture-root \
  --split train \
  --output path/to/new-dataset
```

Use `--split test` for a complete held-out run.
The ingest tool omits light-off frames, frames with mean grayscale below 40,
and frames with grayscale standard deviation below 5 from labels and
evaluation. It
records those frames and the exclusion reason in the image index. Review the
resulting frames before packaging, especially on a new plate surface.
