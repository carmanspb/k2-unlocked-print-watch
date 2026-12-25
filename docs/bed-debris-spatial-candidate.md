# Rear-bed-mask FP32 candidate

This candidate addresses false alarms from changing plate appearance and the
parked toolhead area with a fixed camera mask and a trained spatial classifier.
It replaces the former parent-bounded context filter. The runtime receives the
same single obstruction logit at 640 × 360; threshold 0.75 and two-frame
confirmation are unchanged. Quantization is not part of this candidate.

## Model and fitting exposure

The fixed excluded polygon is `(0,0)`, `(640,0)`, `(640,105)`, `(322,53)`,
`(0,100)`. Its raster mask excludes 50,071 pixels and retains 180,329. It uses
normalized-zero fill and has no live height input. Tests verify that excluded
pixels cannot affect the output and retained pixels still affect inference.
The public model factory retains loaders for the earlier saved architectures.

The encoder is the MobileNetV3 Small feature prefix before its final pointwise
convolution. A 96→64→1 convolutional head returns a spatial maximum. Its features
and head are trainable; there is no minimum with the old classifier's score.

The final 2,000-step continuation ran in 152 seconds on an RTX 5090 with
float32 CUDA, a fixed random seed and fresh AdamW optimizer state. Positive
sampling uses consecutive reviewed pairs and explicit timing windows, with
region supervision for reviewed visible objects. Clear views include controlled
wear-preserving and photometric variations. Source, trainer, input-manifest,
promotion and sequence-plan hashes are retained with the model provenance.

The replay manifest contains 6,677 rows: 4,084 labelled obstructed, 2,464 clear
and 129 unlabelled. The unknown rows are scored but excluded from label accuracy
and fitting labels. Historical labels, including old validation/test splits,
were reused for fitting and selection. This is rehearsal, not held-out accuracy.

Fourteen valid post-print clear views were promoted into fitting; four later
views from that same run were excluded from gradients but are not independent
acceptance. Frames after toolhead movement remain archived and scored while
being excluded from valid alarm decisions and clear-bed fitting. Fourteen
reviewed visible pink-piece views, with five controlled photometric recipes,
added 70 positive rows from one object. Frames before reliable appearance and
after inspection were not assigned invented fitting labels. The later live
captures described below received no gradient updates.

## Actual exported-artifact regression

The full 6,677-row NCNN replay had zero GPU/NCNN threshold disagreements; the
maximum probability difference was approximately 0.0000115. All 2,464 clear
rows remained below 0.75. The 129 unlabelled rows are reported separately.

| Sequence comparison | Same confirmation | Earlier | Later by 1–2 frames | Later by 3–6 frames | Lost |
| --- | ---: | ---: | ---: | ---: | ---: |
| R70's 163 confirmed streams | 96 | 13 | 40 | 14 | 0 |
| Previous 164-stream timing reference | 123 | 1 | 40 | 0 | 0 |

The five newly supervised photometric streams all meet their frame-32/33
confirmation targets. The original pink-piece replay confirms at frame 32,
compared with frame 39 before its promotion into fitting. That improvement is
not independent acceptance. The 164 old timing windows were preserved without
resetting them at each continuation.

Individual-frame positive accuracy is lower than R70: the current replay has
2,802 above-threshold labelled-positive rows and 1,282 below-threshold rows,
including the 70 newly added positives for which no R70 reference is fabricated.
The acceptance rule is consecutive-frame detection over a run, not retention of
every early positive-frame score. The timing table must accompany any claim of
preserved detection; this candidate is not uniformly faster than R70.

Portable fixture checks retain numeric tolerances, model hashes and original
image bytes. Their expected alarm state resets on an explicitly ineligible
frame. An image containing a moving toolhead is not converted into an empty-bed
training negative. Native references identify the current qualified weights;
old measurements are not presented as current measurements.

## K2 Plus native measurements

An idle K2 Plus replayed 55 saved NV12 inputs twice for each model, for 220
inferences. The actual candidate pair matched host scores within 0.0000033,
with no threshold disagreements. Installed R70 assets remained unchanged during
this isolated benchmark.

| Measurement | R70 | FP32 candidate |
| --- | ---: | ---: |
| Median inference | 522.31 ms | 504.61 ms |
| CPU time per frame | 489.30 ms | 479.50 ms |
| Peak runner RSS | 33,104 KiB | 37,308 KiB |

The candidate uses about 4.1 MiB more peak RSS in this run. The timings are a
saved-input comparison, not a guarantee of live camera latency or homing safety.

## Live checks and limits

The exact qualified FP32 weights were installed for owner-authorized field
testing and verified by hash before and after homing. Print Watch restarted
with its original configuration bytes; both feature switches stayed enabled.
No new model backup was created; rollback uses the existing local R70 package.

A relocated pink piece produced consecutive scores 0.970/0.927. A white flat
object produced 0.932/0.882. Both interlock notifications were accepted, and the
exact four NV12 inputs were preserved as excluded-from-training validation.

A further piece was reported missed on an owner-run home. A supervised repeat
caught it at 0.920/0.754. The latter score exceeds threshold by only 0.004, so
this remains an intermittent case. The earlier non-alert run retained a 0.7465
score among its last two measurements, but its full inference images were not
captured; this does not establish its maximum score or the cause of the miss.
The repeat's exact alarm inputs and complete camera-snapshot rise are preserved.
Independent camera snapshots are not assumed to be the service's exact inputs.

Fresh genuinely empty-bed acceptance on the current post-print plate appearance
remains pending. Prior fixtures informed development; the replay is not proof
against new scratches, reflections or wear. No K2 Pro claim is made. The human
owner decides release readiness; source review and CI do not resolve the
intermittent physical case.

## Build and rollback

Use the pinned CPU toolchain and `python -m training.bed_debris.export_ncnn
--output <NEW_OUTPUT_DIRECTORY>` from the repository root. Release preparation
uses that same exporter and packages its verified pair, manifest and license.
Replay the downloaded CI artifact against the complete archived corpus before
claiming that CI reproduced the qualified model. See [development](development.md).

The publication checkpoint contains the exact trained tensors and portable
provenance; its manifest identifies the original qualification checkpoint.
The model source, checkpoint, fixture archive and exported pair are checked
independently. Preserve the existing local R70 pair and restore it with Print
Watch stopped if a controlled field test fails. Runtime-service and homing
changes belong in their separate repositories.
