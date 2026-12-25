# Post-print empty-bed candidate

This candidate suppresses the recorded post-print false-alarm sequences without
raising the threshold or masking the upper image. It is an incremental context
filter, not a validated object localizer or a demonstrated cure for future plate
wear. Live homing acceptance remains pending.

## Model and fitting

The released parent checkpoint is unchanged, including its image extractor,
classifier and two existing linear filters. The new head receives the 96-channel
spatial map before the final pointwise convolution. A 3×3 convolution with 64
outputs, HardSwish and a one-channel pointwise convolution combine evidence
before spatial maximum pooling. The final logit is the minimum of the parent and
head logits. The head adds 55,425 parameters; export estimates rise from 543.145
to 569.795 million FLOPs. No height, plate identity or object category is required.

Fifty-one source keyframes received coarse visual box review. Thirty-eight
training sources, with 110 available original/colour-variant records, supplied
localization supervision; a hand-related example and ambiguous examples were
excluded. The visual extractor stayed frozen. Labelled historical frames were
subsequently reused as retention constraints, including the existing CI fixture
encodings: 3,735 previously correct positive anchors and 2,450 clear anchors,
including repeated fixture views. Unlabelled inputs received no fitting labels.
These are rehearsal counts, not independent object counts or acceptance accuracy.

A first export lost real-debris decisions on JPEG fixture encodings despite
retaining their source images. It was rejected. The selected continuation includes
those reviewed encodings in its declared rehearsal scope and requires wider
score margins. Original captures, rejected checkpoints, source annotations,
feature-cache verification, fitting scripts and reports remain outside Git.

The two exact latest alert frames and a separately sampled 30-frame post-print
rise received no gradient updates. The first evaluation was recorded before any
later regression use. These samples cover one changed post-print appearance;
they do not establish generalization to every later scratch or reflection.

## Regression results

The fresh NCNN export passed all 81 previous fixture frames with unchanged
PyTorch/NCNN numeric tolerances. All five genuine fixture alarm confirmations
retain their original frame. Previously high clear-frame references are
intentionally updated to record suppression.

The complete 6,512-image historical replay has no newly wrong labelled frames,
no lost or later previously confirmed debris alarms and no new clear alarms.
The curated 6,100-image counts remain 3,714 true-positive debris frames, 247 misses
and 2,139 true-negative clear frames. All 19 high clear frames in the broader
replay are suppressed, including its previous confirmed reflective-plate false
alarm. Historical labelled records were reused in fitting; this is retention
verification rather than held-out accuracy. The 129 unlabelled records remain
excluded from accuracy claims.

On the excluded post-print alert pair, scores change from approximately
0.800/0.755 to 0.196/0.037. The sampled rise's former confirming pair becomes
0.139/0.933 and no longer confirms. One isolated active high remains at sampled
frame 7. Another high occurs at frame 30, after inspection ended. The separate
zero-high-frame quality target therefore fails even though neither captured
sequence produces a two-consecutive-frame alarm. These are sampled camera frames,
not the full live service inference stream.

The localization audit is also a limitation: with coarse boxes and a 24-pixel
allowance, peaks fall near objects in 22/39 training examples, 0/2 validation
examples and 4/10 test examples. Those historical images received binary rehearsal
constraints; the validation/test boxes did not supply localization loss. This
small audit is not independent detection accuracy and does not support claiming
that the head reliably localizes physical debris. Further improvement must
address that remaining background dependence.

## Native runner and CI

An idle K2 Plus replayed 52 saved NV12 inputs twice per model through the installed
runner, including the new captures and a two-frame real-debris control. Scores
matched host expectations within the existing 0.01 tolerance, and the real-debris
control retained confirmation. No service restart or motion was needed.

| Measurement | Released parent | Spatial candidate |
| --- | ---: | ---: |
| Median inference | 508.369 ms | 518.480 ms |
| CPU time per frame | 482.229 ms | 489.428 ms |
| Peak runner RSS | 35,384 KiB | 32,872 KiB |

This small run measures about 2% more median inference time. The lower observed
RSS is not a guarantee of reduced memory in every run. K2 Pro is untested.

The fixture archive retains all prior image bytes and extends to 113 frames in
25 sequences. New sequences cover the exact alert pair and the sampled complete
rise. It records the inactive final sample, native scores, source hashes, fitting
roles and model identities. Tests preserve numeric parity checks, exact debris
confirmation timing and the remaining isolated highs. CI rebuilds with the pinned
release exporter; replay its actual artifact before deployment.

## Deployment and rollback

The input/output contract remains RGB 640×360, one sigmoid obstruction score,
threshold 0.75 and two consecutive high frames. No runtime-service or homing
routine change is included. Preserve the released graph, weights and manifest
before a controlled printer test, and restore them if native/live behavior fails.
The native qualification checkpoint and publication checkpoint contain identical
model tensors; publication metadata identifies the native qualification source.
Do not describe the pending live acceptance as completed.
