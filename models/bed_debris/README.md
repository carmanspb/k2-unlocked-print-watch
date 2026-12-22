# K2 Plus bed debris model

This folder contains the selected K2 Plus bed obstruction model. The [checkpoint](k2-plus-bed-debris.pt) is for training and evaluation. The [NCNN weights](k2-plus-bed-debris.ncnn.bin) and [graph](k2-plus-bed-debris.ncnn.param) are the printer runtime export. CI assigns a release version; the filenames remain stable.

## Verify the files

Check each file against [manifest.json](manifest.json) before packaging it. The manifest records SHA-256 hashes, file sizes, input preprocessing, output semantics, and the hash of the labels used for this checkpoint. The manifest identifies the verified NCNN export.

## Use the model

The checkpoint is a Torchvision MobileNetV3 Small binary classifier with maximum pooling. Convert each chamber frame to RGB, resize it to **640 × 360**, scale channels to `[0, 1]`, and normalize them with the means and standard deviations in the manifest. The network returns one logit. Apply sigmoid to obtain an obstruction score. The model receives no printer height, plate ID, or object category.

## CI parity fixtures

[`ci-fixtures.zip`](ci-fixtures.zip) contains 28 ordered 640 × 360 frames across five registered physical plates, a frame manifest, PyTorch and NCNN reference results, and expected two-frame alarm events. The archive is self-contained for CI; its README specifies the input transform, tolerances, and how to reset alarm state between sequences. The archive hash and source dataset revision are recorded in [the model manifest](manifest.json). The archive includes one clear CryoGrip training frame and a held-out two-frame worn CryoGrip alert stored as lossless RGB fixtures. CI compares those scores with the native runner scores from the source NV12 frames and verifies that the pair does not alarm. Image sources and CC BY-SA 4.0 attribution are recorded in the archive.

The tested alarm rule is two consecutive frame scores at or above **0.75** while the bed rises with the chamber light on. The printer service owns camera capture, motion, and pause behavior. The model does not establish that a stop will occur before a collision. K2 Pro performance has not been tested.

## Training and limits

This checkpoint continues the model from PR #9 and updates only its final classifier layer using empty worn CryoGrip captures and historical training replay. The held-out alert pair was excluded from training. The original model descends from random initialization. Its training used reviewed K2 Plus images and saved image variations. The `training_labels_sha256` in the manifest identifies the historical label set used for its final continuation. The published [K2 Plus bed debris dataset](https://huggingface.co/datasets/carman-spb/k2-plus-bed-debris) also contains later additions, so training from its current revision produces a new model rather than the same weights. Use the tools in `training/bed_debris/` to start a new run or continue this checkpoint. Preserve the parent checkpoint hash, training command, seed, software versions, and dataset revision for every continuation.

Reflective plates and objects with little contrast remain difficult. One reviewed dark object on plate 01 did not produce a confirmed alarm in its 20-frame sweep at 0.75. The model has not met the project's full detection and false-alarm target across representative unseen captures. Evaluate a replacement on untouched complete sweeps before changing the printer service.

## License

The checkpoint and NCNN model artifacts are [CC BY-NC-SA 4.0](LICENSE) for noncommercial use. Commercial use requires a separate paid written license from the project owner; contact [carmanspb](https://github.com/carmanspb). The repository's source code is GPL-3.0, the published dataset is CC BY-SA 4.0, and the Torchvision implementation has its own BSD-3-Clause license. The dataset license does not grant commercial rights to the model artifacts.
