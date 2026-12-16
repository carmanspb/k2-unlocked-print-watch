# Failed-print MobileNetV4 chamber-camera research

Research date: 2026-12-15. **No failed-print model is approved for release or printer deployment.** This checkpoint was trained on SKZ Platform data under CC BY-SA 4.0 and is marked `release: false`; it cannot initialize a releasable run.

## Scope and source intake

Print Watch uses the full 16:9 chamber camera. The target model identifies visible failures in that image. It does not use a nozzle camera.

- Backbone: [`timm/mobilenetv4_conv_small.e3600_r256_in1k`](https://huggingface.co/timm/mobilenetv4_conv_small.e3600_r256_in1k), Apache-2.0, revision `6a0bb3a4455f6cf6bd059ce91c78aaee22189931`. The ImageNet head was replaced. See [upstream notices](UPSTREAM-NOTICES.md).
- SKZ Platform: CC BY-SA 4.0, revision `ca192db90b68cd5df4f8a0adcd7dbb9c1b8699fa`; 3,145 whole-platform images and 3,145 annotation files. The audit found 1,436 images with at least one spaghetti box. Sixteen sampled positives and sixteen sampled no-spaghetti images were visually checked. Its printer identities remain unknown.
- Bambu: CC BY 4.0, revision `d53baa782e6924d17cd1f689ab7272a479cbe3fc`. Four timelapses were sampled; three apparently normal prints yielded 36 provisional negative frames. The ambiguous fourth sequence was excluded. No confirmed failure onset was found.
- SKZ Nozzle: audited because it was in the initial source list, then excluded from the chamber-camera task. An exploratory close-up evaluation was run before the scope correction. Its results are not used for chamber-model selection or readiness claims. **No nozzle images were used for training or validation.**
- Wangdada, FF68Ch4, Kaggle, and Spaghetti 3D were not imported because their export, provenance, terms, or image overlap checks remain open. See [source decisions](sources.json).

## Mixed chamber-view experiment

248 staged SKZ Platform and Bambu frames included four exact duplicate pairs and 42 identical perceptual-hash clusters. After removing those clusters, 143 images remained: 117 Platform and 26 Bambu. The research split used broad SKZ `Profile_...` prefixes to avoid random frame mixing. Training held 63 spaghetti positives and 45 negatives; validation held 28 positives and 7 negatives. Platform images in both partitions share the same source camera and contributor, so validation does **not** measure transfer to another chamber or printer. No K2 sequence was available for the first training run. A K2 Plus failure timelapse and a runout timelapse were supplied later and reserved for evaluation.

The entire source image was bilinearly resized to 640×360 without cropping (SKZ Platform 1920×1080; reviewed Bambu 1760×1080). The Bambu aspect ratio was stretched slightly; this is a limitation of the research run. K2 runtime input is a full 16:9 640×360 chamber frame. Images were decoded as RGB, divided by 255, and normalized with ImageNet mean `(0.485, 0.456, 0.406)` and standard deviation `(0.229, 0.224, 0.225)`. Training used brightness, contrast, and color factors from 0.8 to 1.2 plus optional horizontal mirroring. The sole output is a spaghetti logit followed by sigmoid. The other failure classes lacked sufficient reviewed mixed-camera labels.

The frozen-head baseline used the pinned backbone, a zero-initialized linear head, AdamW, batch 8, learning rate `1e-4`, seed 42, and 12 epochs. The backbone stayed in evaluation mode. Fine-tuning started from that checkpoint with batch 4, learning rate `1e-5`, and 6 epochs. Checkpoint selection used validation loss.

## Chamber-view results

Image-level metrics at threshold 0.5 on 35 profile-held SKZ Platform images:

| Model | TP / FP / FN | Precision | Recall | AUROC | Average precision | Brier | ECE (10 bins) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen head | 28 / 7 / 0 | 0.800 | 1.000 | 0.735 | 0.932 | 0.159 | 0.103 |
| Fine-tuned | 24 / 4 / 4 | 0.857 | 0.857 | 0.842 | 0.961 | 0.146 | 0.138 |

The fine-tuned model improved image ranking but still flagged four of seven known negative validation images. Some false negatives show loose filament under blue lighting. The small, imbalanced validation set and shared camera prevent a reliable alert threshold. These sources have no verified real-time timestamps or failure onset labels, so false alarms per print and detection delay remain unmeasured. The actual notification rule has not been validated.

The fine-tuned research checkpoint is 9.7 MB and its ONNX export is 9.5 MB. ONNX Runtime and PyTorch logits differed by at most `3.814697265625e-06` on a full-frame Bambu image after the documented preprocessing. The checkpoint records `release: false`, `research_shared_identities: true`, its source list, checkpoint revision, and manifest SHA-256 `a48b2538011240559b70a57a0f10a51c513a09eb651563c1045a02eae69e0712`.

## Printer resources and recommendation

The owner measured the MobileNetV4 architecture on K2 Plus at 640×360: 1.25 s mean model inference, 1.24 s model CPU time, 55.9 MiB peak runner memory, and 1.98 s capture-start-to-result. The prior MobileNetV3 Large values were 1.70 s, 1.65 s, 89.4 MiB, and 2.65 s. These are resource measurements, not accuracy of this trained checkpoint. Full Print Watch service memory and K2 Pro performance were not measured for this candidate; the printer service was not altered.

**Do not replace MobileNetV3 Large with these weights yet.** The MobileNetV4 architecture remains promising for K2 resources, but the independent K2 Plus chamber test fails at the 0.5 spaghetti threshold. The next training set needs reviewed positives and negatives from multiple chamber cameras, with full K2 Pro and K2 Plus sequences held out and real-time onset labels. Do not fine-tune a release model from this SKZ-derived checkpoint.

## Expanded chamber research and K2 Plus transfer check

A second research run staged 583 SKZ Platform images and 48 reviewed normal frames from 12 Bambu timelapses across two contributors. Exact SHA-256 duplicates and identical within-sequence dHash frames were removed, leaving 447 images: SKZ train 126 spaghetti-positive/176 negative, SKZ profile-held validation 54 positive/47 negative, Bambu train 20 negative, and Bambu contributor-held test 24 negative. These Bambu negatives are provisional visual labels. The post-training audit still flags 56 perceptual similarity groups, including 11 that span SKZ train and validation. Those candidates require visual review; the SKZ metrics may be optimistic. SKZ contributor, camera, and unknown printer identities also remain shared across train and validation, so this is still a research split. The K2 clips were never used in training, checkpoint selection, or threshold selection. No nozzle images were used.

The frozen head trained for 8 epochs with AdamW, batch 16, learning rate `1e-4`, seed 42. The backbone fine-tuned from its best checkpoint for 5 epochs, batch 8, learning rate `1e-5`. Both used the same full-frame preprocessing above. The expanded manifest SHA-256 is `d4cc5c84fe88e99da0a8133d7f509b940da33c4de90e6c50045f980bb1b93966`. Research weights, export, manifest, audits, predictions, and provenance are stored in an outside-Git research directory.

At 0.5 on 101 SKZ profile-held images, the expanded fine-tuned head had 34 TP, 7 FP, and 20 FN (precision 0.829, recall 0.630, AUROC 0.861, average precision 0.894, Brier 0.157, ECE 0.119). On 24 normal Bambu frames from a contributor absent from training, it produced zero frame alarms. Those 24 frames represent six correlated timelapses, not 24 independent prints; no real-time notification rate can be computed.

The owner supplied `m2-res_1080p.mp4`, a 1920×1080 K2 Plus chamber timelapse. The printed object visibly moves off the bed, then loose red filament accumulates. We sampled one full frame per video second and reserved the entire sequence for evaluation. Nineteen unambiguous tangled-filament frames (video seconds 3–21) were labeled spaghetti-positive; ambiguous transitions were left unknown. The first research candidate scored every such frame below 0.5 (range 0.287–0.438). The expanded candidate also missed every positive frame (range 0.191–0.413), so a 3-consecutive-frame notification rule would not fire at the 0.5 threshold. Video seconds are edited timelapse time, not print time; detection delay in minutes cannot be inferred. This is one held-out K2 Plus print and no K2 Pro evidence. The detachment and later spaghetti are distinct observable events; the current single-label head does not model detachment.

The owner also supplied `m2-res_1080p_runout.mp4`, another 1920×1080 chamber timelapse. Its event is reported as filament runout, but the sampled images do not show a visually distinctive runout cue. The expanded model's spaghetti probabilities were 0.097–0.156 over six sampled frames. We did not add a runout label to the image head or treat these frames as confirmed healthy. A printer filament sensor or print-progress signal would be more direct evidence for runout. Both source clips remain outside Git; derived frames, contact sheets, labels, and per-frame scores are outside Git under `failed-print-research/k2-user-video/` and `failed-print-research/k2-runout-video/`.

The expanded ONNX export is 9,950,135 bytes. Its logits matched PyTorch within `3.814697265625e-06` on a full-frame Bambu image after the documented preprocessing. The export was scored on CPU on the remote training host. This trained checkpoint has **not** been benchmarked on K2 hardware; the earlier K2 Plus numbers measure the architecture, not this checkpoint or the full service. It remains `release: false` and must not initialize releasable weights.

**Decision:** do not deploy this candidate. The K2 failure sequence shows a concrete transfer miss despite improved SKZ validation ranking. The next useful data are multiple whole-chamber positive sequences with varied printers, angles, materials, lighting, and onset timing. Keep each print intact in a held-out partition. A temporal object-motion signal for detachment is worth a separate experiment after its target and false-alarm rules are defined.

## Cross-camera two-output research run

A later experiment used the same pinned Apache-2.0 MobileNetV4 checkpoint and trained separate `spaghetti` and `detachment` logits. It did **not** initialize from the earlier SKZ-derived checkpoints. Its 547 full-frame samples were: 385 SKZ Platform images after removing 18 validation images in train/validation perceptual-similarity groups; 100 onset-labeled 1920×1080 frames from two complete prints in the EmptyDeck P2 environment; 18 reviewed 1920×1080 Zenodo frames from three camera angles showing attached parts with or without stringing; and 44 reviewed Bambu normal frames. The two EmptyDeck sequences were split by print, one for training and one for validation. The entire owner-supplied K2 Plus failure clip stayed outside training and checkpoint selection. No nozzle images were used.

The EmptyDeck source states CC BY-NC 4.0 and is **research only** for this project. The Zenodo source is CC BY 4.0. The SKZ Platform source remains CC BY-SA 4.0. This checkpoint is marked `release: false` and must not initialize any model intended for the paid commercial license. Bambu normal labels remain provisional. The Zenodo stringing labels were recorded for provenance but were not trained as a third output because these 18 frames come from one print and provide no independent validation sequence. Exact duplicates: zero. The audit still flags 68 perceptual-similarity groups, including 11 that span the two EmptyDeck print sequences sharing one camera setup; validation is not a held-out printer or camera test.

The research configuration used the whole image at 640×360 with the documented preprocessing, AdamW and seed 42. The frozen head trained for 8 epochs with batch 16 and learning rate `1e-4`; the fine-tuned model started from that head, trained for 5 epochs with batch 8 and learning rate `1e-5`, and was chosen by validation loss. The [reproduction script](run_crosscamera_research.sh) expects the research manifest outside Git. Its SHA-256 is `327cf814d1f3bf41424ceb0ca65aa861de99cc8b55f41ef7f2897606cf7be047`.

At threshold 0.5 on the 133-image research validation split:

| Model | Class | TP | FP | FN | Precision | Recall | AUROC | Brier | ECE |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen head | Spaghetti | 2 | 0 | 37 | 1.000 | 0.051 | 0.885 | 0.149 | 0.091 |
| Fine-tuned | Spaghetti | 23 | 8 | 16 | 0.742 | 0.590 | 0.908 | 0.114 | 0.098 |
| Frozen head | Detachment | 26 | 12 | 4 | 0.684 | 0.867 | 0.697 | 0.238 | 0.149 |
| Fine-tuned | Detachment | 28 | 19 | 2 | 0.596 | 0.933 | 0.730 | 0.227 | 0.153 |

The detachment validation print's 20 pre-onset frames generated 19 frame alarms at 0.5. A three-consecutive-frame rule first fires at video second 48, long before the published onset frame 460. At threshold 0.7, no pre-onset frames alarm, but the rule never fires after onset either. Its pre-onset probabilities range 0.465–0.645, overlapping the post-onset range 0.479–0.662. These video seconds are not verified real print time. The 24 normal frames from six Bambu timelapses held out by contributor generated no frame alarms for either class, but they do not establish false alarms per print during normal real-time operation.

On the supplied K2 Plus detachment-then-spaghetti timelapse, neither model reached 0.5 for either output on any of 19 clearly tangled sampled frames. The fine-tuned maxima were 0.268 for spaghetti and 0.246 for detachment. Thus the notification rule would miss the only K2 Plus failure sequence available. This K2 clip has already guided iterative experiment choices, so it is a development diagnostic rather than a pristine final test. The runout clip remains visually ambiguous as a runout label; its fine-tuned probabilities stayed below 0.070 for spaghetti and 0.094 for detachment on six sampled frames.

The fine-tuned ONNX file is stored with both research checkpoints, source sample manifests, audits, per-frame predictions, provenance hashes, and Apache notices in an outside-Git research directory. ONNX Runtime and PyTorch logits differed by at most `3.337860107421875e-06` on a full-frame validation image. This trained checkpoint has not been measured on K2 hardware or inside the full Print Watch service. The earlier 1.25 s and 55.9 MiB K2 Plus measurements apply to the architecture, not this checkpoint.

**Decision:** do not deploy or use these weights for a release model. The added detachment output is poorly calibrated even on the shared-camera validation print, and both outputs miss the K2 Plus failure. More independent whole-chamber positive prints are needed. For detachment, a temporal comparison of the part against bed landmarks is a more direct next experiment than a single-frame label alone.

## Full-frame pooling ablation

A follow-up research run trained two fresh Apache-initialized spaghetti-only MobileNetV4 models on the same cross-camera manifest, schedule, augmentations, and frozen BatchNorm statistics. One used global average pooling; the other used spatial LogSumExp pooling at temperature 2.0. At threshold 0.5, average pooling yielded validation TP/FP/FN `32/6/7` and LogSumExp `17/4/22`. Neither reached 0.5 on any of the 15 visibly failed frames in the held-out K2 Plus clip; neither would trigger a three-consecutive-frame alert. Both had 0 alarms on the 24 held-out Bambu normal frames. The validation split still shares SKZ camera identity, so it is exploratory. Both ONNX exports matched PyTorch within `7.2e-7` at 640×360. The full outside-Git report, examples, weights, predictions, and hashes are in an outside-Git research directory.

This test does not support switching to LogSumExp with the current source mix. Neither trained model is ready for the printer service. Seven local Roboflow ZIPs were also audited separately under `failed-print-research/edge-fdm-preview/`; most are square generated exports with extensive shared source lineage, so they were not added to this controlled ablation.

## Binary visible-failure research run

A further run used the same Apache-2.0 timm initialization and 640×360
preprocessing, but trained one `visible_failure` probability. The target was
positive for reviewed spaghetti or detachment, negative only when both were
reviewed negative, and unknown otherwise. This yielded 327 full-frame samples
from SKZ Platform, EmptyDeck, Bambu, and Zenodo; 220 incomplete-label samples
were excluded. A source/class-balanced frozen head trained for 8 epochs,
followed by 5 epochs of backbone fine-tuning. The K2 Plus clip was held out
throughout, and the runout clip was excluded. The research-only manifest is
SHA-256 `33c1666df96e7339b3033907c9f81c09864deba9cc68e6fae3fdab0ac0183322`.

At 0.5, the fine-tuned model had 67 TP, 9 FP, and 2 FN on the exploratory
89-image validation split, and no frame alarms on 24 held-out normal Bambu
frames. However, **all 24 reviewed K2 Plus failure frames remained below 0.5**:
15 red detachment/spaghetti frames scored 0.049–0.099 and 9 later black
failure frames scored 0.020–0.036. The three-consecutive alert never fired. The frozen-head
baseline detected only one of those frames and gave pre-failure scores up to
0.466. The black event was discovered after the initial red-only evaluation;
older paragraphs above incorrectly call later frames an empty bed or count
transition frames 18–21 as spaghetti. The precise black failure subtype and
onset remain to be confirmed. The validation split shares camera identity, and its 20 pre-onset
EmptyDeck frames generated 9 false positives after fine-tuning. Neither model
is ready for K2 alerts. The fine-tuned checkpoint SHA-256 is
`8bb5232c115182d2d3b841ebe2617c36cdbf04ee065dff24a533d24d5077a9f2`;
its ONNX export SHA-256 is
`89ce849b83334ceb1c68b88377314d17da5a05046c9019416017aba6546b2e94`.
Export parity maximum absolute logit error was `2.3842e-7`. The source mix
contains CC BY-SA and CC BY-NC data, so the checkpoint cannot enter the
planned commercial licensing path. Full provenance, metrics, predictions,
weights, and failure examples are outside Git under
`failed-print-research/visible-failure-v1/REPORT.md`.
