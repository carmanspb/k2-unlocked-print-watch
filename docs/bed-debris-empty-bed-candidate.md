# Empty-bed debris model qualification

This is the historical qualification record for bed-debris v1.1.3. See the
[spatial-context continuation](bed-debris-spatial-candidate.md) for the current
post-print candidate and its remaining acceptance limits.

This continuation reduces empty-bed alarms while preserving the released model's
image features and classifier. Two linear filters use the existing classifier
features; the final logit is the minimum of the original classifier and both
filters. The runtime contract remains RGB 640 × 360, sigmoid score, threshold
0.75, and two consecutive high frames for one alarm.

## Training and evaluation scope

The first filter used complete new empty-bed rises, saved empty-bed failures,
recorded lighting/noise variants and historical training replay. Separate rises
were reserved for validation and evaluation. The second filter used 461 clear
Creality-plate images and 3,469 previously correct debris training images.
Two complete clear runs (59 original frames previously in validation/test) were
explicitly promoted into the derived training labels; their source archive was
not modified. A fresh independent 25-frame empty-bed rise remained outside fitting
and selection. These historical failures are reused training/regression evidence,
not untouched acceptance results.

The complete replay contains 6,512 image records: 6,100 curated historical images,
four additional reflective-plate stress images, 181 supplemental images, 85 older
empty-rise frames, 97 additional empty-rise frames, 18 saved false-alarm frames,
25 fresh empty-rise frames, and two known worn-plate debris controls. Among the
supplemental images, 129 have no labels; their alarm outcomes support regression
comparison, not an accuracy claim.

On the curated corpus, the five high-scoring clear frames now fall below
threshold. The existing 3,714 true-positive and 247 false-negative debris frames
are unchanged. Across 188 historical sequences, previously detected debris
alarms retain their first confirmation frame. The previous missed debris cases
remain. These are frame counts and must not be interpreted as object counts.

Across the broader replay, one reflective-plate clear sequence still produces a
false alarm: three consecutive high frames cause one notification. Another
16 clear frames score high in isolation. The fresh rise contributes two isolated
high frames and no alarm. This candidate does not establish zero false alarms
or guaranteed collision prevention. K2 Pro has not been tested.

## Build and CI coverage

The self-contained fixture expands from 28 to 81 frames across 23 ordered
sequences. Existing coverage is retained. New coverage includes the five
corrected Creality frames in contiguous windows, all nine saved alert pairs, the
complete fresh rise including its isolated highs, and a two-frame debris control.
Each sequence resets confirmation/notification state. Source image hashes,
roles, licenses, model hashes and measured references are inside the archive.

CI uses the pinned CPU toolchain and the same exporter as release preparation.
It runs the fixture, filter and export-reference tests, checks image/archive
integrity and model identity,
compares fresh PyTorch/NCNN logits and scores with stored measurements, checks
native-runner references, and verifies expected alarm timing. Existing numeric
tolerances remain unchanged. A controlled negative check rejects the released
model on the new Creality start window: its first two scores are approximately
0.969 and 0.992, versus 0.675 and 0.679 for this candidate.

See [development](development.md#reproduce-the-bed-debris-ci-build) for the local
build command. The export receipt identifies the actual checkpoint, fixture,
tool versions and output graph/weight hashes. Replay the full private corpus
against the actual CI artifact before deployment; the portable fixture is a
build regression check rather than a full accuracy benchmark.

## Printer resource check and rollback

An idle-printer standalone benchmark ran 40 inferences per candidate. Relative
to the saved first-filter candidate, median inference time was 500.879 to
499.087 ms; CPU time was 483.305 to 483.584 ms/frame. Peak runner RSS increased
from 31,552 to 35,524 KiB. This shows no measured inference slowdown in this
small sample; it does not guarantee every future run's timing.

No candidate was installed and no model service was restarted for this check.
The earlier candidate and raw evidence remain archived. The runtime model uses
the existing single-output contract, so rollback uses the previous model package.
The native qualification checkpoint and publication checkpoint contain identical
model tensors. Publication metadata removes an inherited workstation path and
stale metrics; manifests retain both checkpoint hashes for provenance.
