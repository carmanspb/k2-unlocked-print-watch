# K2 Plus bed-debris model

The selected model is an **FP32** MobileNetV3 Small spatial classifier with a
fixed rear-bed mask. It returns one obstruction logit. Quantization is not used.
The [checkpoint](k2-plus-bed-debris.pt), [NCNN weights](k2-plus-bed-debris.ncnn.bin)
and [graph](k2-plus-bed-debris.ncnn.param) are identified by
[manifest.json](manifest.json). Verify their hashes before packaging.

## Input and alarm contract

Convert each chamber frame to RGB at **640 × 360**, scale channels to `[0, 1]`,
and apply the manifest's ImageNet normalization. The model masks normalized
pixels above the two line segments joining `(0, 100)`, `(322, 53)` and
`(640, 105)`. The polygon is fixed camera geometry selected from a reviewed
plate view near Z30; live Z, plate identity and object categories are not inputs.
Masked pixels are filled with normalized zero, independently of image content.

The encoder ends before the last MobileNet pointwise convolution. A spatial
head maps its 96-channel features through a 3×3 convolution, HardSwish and a
one-channel convolution, then takes the spatial maximum. Unlike the previous
context-filter model, its output is not bounded by the old classifier. The
checkpoint architecture is `mobilenet_v3_small_spatial_bed_roi`.

Apply sigmoid to the output. The alarm rule remains **two consecutive eligible
inspection scores at or above 0.75**. The separate printer service owns camera
capture, inspection start/end and the obstruction interlock. Toolhead motion is
an invalid inspection input; masking does not replace that runtime contract.

## Training and regression scope

The selected continuation used CUDA on an RTX 5090, reviewed object regions,
sequence-pair supervision and controlled brightness, hue, saturation and noise
variants. Fourteen post-print empty views and fourteen visible views of a small
pink piece were explicitly promoted into fitting. Five photometric versions of
the latter produce 70 rows, not 70 independent objects. Historical labels and
old validation/test splits were reused for rehearsal; this corpus is not an
independent accuracy test. Unlabelled records receive no fitting labels.

The 6,677-row actual NCNN replay preserves all 163 R70-confirmed streams and
meets the 169 current timing targets, including five new photometric streams.
All 2,464 labelled clear frames stay below threshold. This is sequence-level
retention: individual debris-frame decisions are not all preserved. Relative
to R70, 14 streams confirm 3–6 frames later; relative to the previous candidate's
fixed timing windows, none exceeds the allowed two-frame delay. The original
pink-piece replay improves from confirmation at frame 39 to frame 32.

See the [qualification record](../../docs/bed-debris-spatial-candidate.md) for
comparisons, fitting exposure, native measurements and remaining acceptance.
The generic trainer can continue this checkpoint using
`--architecture mobilenet_v3_small_spatial_bed_roi --pooling maximum` and
`--init-checkpoint models/bed_debris/k2-plus-bed-debris.pt`. It does not reproduce
the archived sequence-pair and region-supervision recipe by itself.

## CI and deployment

[ci-fixtures.zip](ci-fixtures.zip) contains 127 images in 32 sequences. It retains
all 113 original fixture images and adds reviewed regression cases. Its manifest records image hashes, fitting roles,
inspection eligibility and model identity. Expected results record current
PyTorch/NCNN scores and genuine native references. Ineligible frames are still
scored but reset the consecutive-frame alarm state. CI uses the same pinned
FP32 exporter as release preparation and checks the actual packaged files.

Native saved-image benchmarking passed on K2 Plus. Live homing detected a
relocated pink piece and a white flat object. A further owner-reported missed
piece was caught on a repeat, with the second score only 0.754 at a 0.75
threshold; that case remains intermittent. Fresh empty-bed acceptance on the
current post-print appearance is still pending. These results do not establish
zero future false alarms or reliable detection of every small object.

Keep the existing local model package for rollback. This model changes neither
service configuration nor homing behavior. K2 Pro is untested.

## License

The checkpoint and NCNN model artifacts are [CC BY-NC-SA 4.0](LICENSE) for noncommercial use. Commercial use requires a separate paid written license from the project owner; contact [carmanspb](https://github.com/carmanspb). The repository's source code is GPL-3.0, the published dataset is CC BY-SA 4.0, and the Torchvision implementation has its own BSD-3-Clause license. The dataset license does not grant commercial rights to the model artifacts.
