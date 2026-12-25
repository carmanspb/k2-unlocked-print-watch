# K2 Plus bed debris model

This folder contains the selected K2 Plus bed obstruction model. The [checkpoint](k2-plus-bed-debris.pt) is for training and evaluation. The [NCNN weights](k2-plus-bed-debris.ncnn.bin) and [graph](k2-plus-bed-debris.ncnn.param) are the printer runtime export. CI assigns a release version; the filenames remain stable.

## Verify the files

Check each file against [manifest.json](manifest.json) before packaging it. The manifest records SHA-256 hashes, file sizes, input preprocessing, output semantics, and the hash of the labels used for this checkpoint. The manifest identifies the verified NCNN export.

## Use the model

The checkpoint is a Torchvision MobileNetV3 Small binary classifier with maximum pooling. Convert each chamber frame to RGB, resize it to **640 × 360**, scale channels to `[0, 1]`, and normalize them with the means and standard deviations in the manifest. The network returns one logit. Apply sigmoid to obtain an obstruction score. The model receives no printer height, plate ID, or object category.

This candidate keeps the parent's image features, classifier and two linear empty-bed filters frozen. A 55,425-parameter spatial-context head branches before the last pointwise convolution, combines neighboring features and reduces its single-channel map to one logit. The final output is the minimum of the parent and context logits, so the candidate cannot increase the parent's score. No image area is masked. The checkpoint architecture is `mobilenet_v3_small_guarded_spatial`; earlier guarded checkpoints remain supported.

Training this candidate uses reviewed coarse object boxes and labelled historical retention constraints. The generic binary-image trainer does not reproduce that supervision. Preserve the archived parent, source annotations, feature-cache checks, fitting protocol and native qualification checkpoint when continuing it.

For ordinary full-model continuation, the generic trainer accepts
`--architecture mobilenet_v3_small_guarded_spatial --pooling maximum`
with `--init-checkpoint models/bed_debris/k2-plus-bed-debris.pt` and the
reviewed dataset/output arguments. This optimizes all parameters and does not
reproduce the frozen-parent spatial fitting protocol.

## CI parity fixtures

[`ci-fixtures.zip`](ci-fixtures.zip) contains 113 ordered 640 × 360 frames in 25 sequences. It retains all prior fixture images and all five real-debris confirmation frames, and adds the exact post-print false-alarm pair plus a separately sampled 30-frame rise. Images, sources, CC BY-SA 4.0 attribution, hashes and fitting/evaluation roles are recorded inside the archive. CI checks model identity, fresh PyTorch/NCNN scores against stored references, native-runner references, threshold flags and confirmation timing. Numeric tolerances are unchanged.

The new alert pair stays below threshold. The sampled rise has one isolated high score during inspection and another after inspection ended; neither creates a two-frame alarm in these samples. These are independent camera samples, not the full service inference stream. The previous clear fixture high scores are now suppressed. See the [qualification record](../../docs/bed-debris-spatial-candidate.md) before deployment.

The tested alarm rule is two consecutive frame scores at or above **0.75** while the bed rises with the chamber light on. The printer service owns camera capture, motion, and pause behavior. The model does not establish that a stop will occur before a collision. K2 Pro performance has not been tested.

## Training and limits

The spatial head received localization supervision from 38 reviewed source images and their available colour variants. Historical labelled images and the existing CI fixtures were then reused as explicit retention fitting constraints. Unlabelled inputs received no fitting labels. This historical replay is development evidence, not an independent accuracy test. The 32 new post-print captures received no gradient updates; their first evaluation is recorded separately from later regression checks.

The exported candidate preserves all 3,714 true-positive frames and the 247 existing misses in the curated 6,100-image corpus. The complete 6,512-image historical replay has no newly wrong labelled frames or lost/later confirmed debris detections. All 19 previously high clear frames in that broader replay are suppressed. This does not establish zero future false alarms. A coarse spatial-peak audit still finds background shortcuts, so this head is a context filter rather than a validated object localizer.

Native saved-frame replay and CPU/RAM checks passed on a K2 Plus. Live homing acceptance remains pending. The runtime interface, threshold and two-frame rule are unchanged; rollback uses the previous model package. Preserve the parent before replacing files. K2 Pro has not been tested.

## License

The checkpoint and NCNN model artifacts are [CC BY-NC-SA 4.0](LICENSE) for noncommercial use. Commercial use requires a separate paid written license from the project owner; contact [carmanspb](https://github.com/carmanspb). The repository's source code is GPL-3.0, the published dataset is CC BY-SA 4.0, and the Torchvision implementation has its own BSD-3-Clause license. The dataset license does not grant commercial rights to the model artifacts.
