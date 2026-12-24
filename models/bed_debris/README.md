# K2 Plus bed debris model

This folder contains the selected K2 Plus bed obstruction model. The [checkpoint](k2-plus-bed-debris.pt) is for training and evaluation. The [NCNN weights](k2-plus-bed-debris.ncnn.bin) and [graph](k2-plus-bed-debris.ncnn.param) are the printer runtime export. CI assigns a release version; the filenames remain stable.

## Verify the files

Check each file against [manifest.json](manifest.json) before packaging it. The manifest records SHA-256 hashes, file sizes, input preprocessing, output semantics, and the hash of the labels used for this checkpoint. The manifest identifies the verified NCNN export.

## Use the model

The checkpoint is a Torchvision MobileNetV3 Small binary classifier with maximum pooling. Convert each chamber frame to RGB, resize it to **640 × 360**, scale channels to `[0, 1]`, and normalize them with the means and standard deviations in the manifest. The network returns one logit. Apply sigmoid to obtain an obstruction score. The model receives no printer height, plate ID, or object category.

This candidate preserves the saved full-sweep parent's image features, classifier, and first empty-bed filter. A second linear filter uses the same 1,024 classifier features. The output is the minimum of all three logits, so it cannot increase the saved parent's score. The checkpoint architecture is `mobilenet_v3_small_guarded_plate`; the model loader supports both this architecture and the earlier `mobilenet_v3_small_guarded`. The runtime receives one obstruction score with the same threshold and confirmation rule.

For a new continuation through `training.bed_debris.train`, pass
`--init-checkpoint models/bed_debris/k2-plus-bed-debris.pt`
`--architecture mobilenet_v3_small_guarded_plate --pooling maximum`
and the reviewed dataset/output arguments. The generic trainer optimizes all
parameters; reproducing this candidate's filter-only fit requires its recorded
frozen-parent training protocol.

## CI parity fixtures

[`ci-fixtures.zip`](ci-fixtures.zip) contains 81 ordered 640 × 360 frames in 23 sequences covering five registered physical plates, a frame manifest, PyTorch and NCNN reference results, and expected two-frame alarm events. The archive is self-contained for CI; its README specifies the input transform, tolerances, and how to reset alarm state between sequences. The archive hash and source dataset revision are recorded in [the model manifest](manifest.json). The archive includes one clear CryoGrip training frame and a held-out two-frame worn CryoGrip alert stored as lossless RGB fixtures. CI compares those scores with the native runner scores from the source NV12 frames and verifies that the pair does not alarm. Additional sequences cover all five corrected Creality frames, every saved false-alarm pair, the full fresh rise with its isolated high scores, and a worn-plate debris positive control. CI checks fixture/checkpoint identity and measured score references as well as threshold flags and first-alarm timing. Image sources and CC BY-SA 4.0 attribution are recorded in the archive.

The tested alarm rule is two consecutive frame scores at or above **0.75** while the bed rises with the chamber light on. The printer service owns camera capture, motion, and pause behavior. The model does not establish that a stop will occur before a collision. K2 Pro performance has not been tested.

## Training and limits

This candidate continues the saved full-sweep candidate `be8d01f61986`, which descends from the worn-CryoGrip model from PR #11. Only the second filter's 1,025 parameters are trained. Training uses 461 clear Creality-plate images and 3,469 previously correct debris training images. Two complete clear capture runs (59 frames formerly validation/test) are explicitly reassigned to training in the derived labels; original archive labels remain unchanged. A fresh 25-frame physical rise is reserved for evaluation and receives no gradient updates. Historical images also serve as reused regression/selection evidence, not untouched acceptance tests. Preserve the parent checkpoint, derived labels, split migration, commands, tool versions, and selected checkpoint.

Replay of 6,512 images fixes all five clear-frame errors in the curated 6,100-image corpus without adding labeled errors or delaying the previously detected debris alarms. The existing 247 below-threshold debris frames remain. The fresh rise has no confirmed alarm, but two isolated high scores remain. Four additional clear-labeled dark reflective PEY images outside the curated corpus remain high, including consecutive frames; this pre-existing broader-corpus false-alarm risk is unchanged. The model therefore does not meet a global zero-false-alarm target.

Reflective plates and objects with little contrast remain difficult. One reviewed dark object on plate 01 did not produce a confirmed alarm in its 20-frame sweep at 0.75. The model has not met the project's full detection and false-alarm target across representative unseen captures. Evaluate a replacement on untouched complete sweeps before changing the printer service.

See the [qualification record](../../docs/bed-debris-empty-bed-candidate.md) for training scope, build regression coverage, remaining errors, and printer resource measurements.

## License

The checkpoint and NCNN model artifacts are [CC BY-NC-SA 4.0](LICENSE) for noncommercial use. Commercial use requires a separate paid written license from the project owner; contact [carmanspb](https://github.com/carmanspb). The repository's source code is GPL-3.0, the published dataset is CC BY-SA 4.0, and the Torchvision implementation has its own BSD-3-Clause license. The dataset license does not grant commercial rights to the model artifacts.
