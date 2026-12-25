# Failed-print MobileNetV4 (640×360)

This is a MobileNetV4-Conv-Small image classifier. The **architecture comes
from timm**; the **trained weights come from PrintGuard Light** by Oliver
Bravery. We adapted the ONNX export to use the full 640×360 chamber image and
corrected the spatial-pooling normalization for its 12×20 feature map. The
FP32 control retains the original learned tensors. The exact source,
adaptation, and artifact hash are in [manifest.json](manifest.json).

Decode RGB, bilinearly resize the entire frame to 640×360, scale bytes to
`[0,1]`, and normalize with ImageNet mean `(0.485, 0.456, 0.406)` and std
`(0.229, 0.224, 0.225)`. Feed NCHW float32 to `input`. `prob` is one failure
probability; do not apply another sigmoid. The model does not name the failure
type. [metadata.json](metadata.json) records this input and output contract.

The [weights license](licenses/LICENSE.md) is AGPL-3.0-only with required PrintGuard
and Oliver Bravery attribution, or a separate written commercial license from
Oliver. [Third-party notices](licenses/THIRD_PARTY_NOTICES.md) credit the timm starting
checkpoint and describe our ONNX adaptation. These weights are **not** under
K2 Unlocked's CC BY-NC-SA or commercial model license.

## Release preparation

The failed-print export action builds **classifier-QAT INT8** by default.
The [source coefficients and activation scales](classifier-qat.json) apply
only to the pinned FP32 ONNX. The 1,280 coefficients replace
`onnx::MatMul_578`. The bias, backbone and pooling stay frozen.
The coefficients inherit the [PrintGuard terms](licenses/LICENSE.md).

The classifier was fitted to the FP32 spatial and pooled logits with
straight-through weight rounding, a weight anchor and frozen ARM INT8
features (16 full-batch Adam steps at 0.00016). CI reproduces conversion
from the committed coefficients. It needs neither training nor private
images. Calibration used 64 frames with KL scales except for convrelu_0
(input range), convrelu_1 and conv_50 (range corrections). NCNN recomputes
weight scales from the original model with a constant probe. CI replaces
every probe activation scale and checks the full table, QAT ONNX, NCNN
graph and weight digests before accepting the export.

Run **Verify failed-print model** to exercise the release archive and
standalone FP32 control. For a local build use the dependencies and converter
archive pinned in `.github/actions/failed-print-export/action.yml`. Set
`OMP_THREAD_LIMIT=1` and run from the repository root.

```sh
python models/failed_print/tools/verify_runtime.py --tools "$NCNN_BIN" --output dist/failed-print
python models/failed_print/tools/verify_runtime.py --precision fp32 --output control
python tests/test_failed_print_int8.py dist/failed-print control
```

NCNN uses `in0` and `out0` with a single failure probability. The paired
service defaults to 0.67 for INT8. Both the first frame and a fresh
confirmation must reach the threshold. For rollback use the previous FP32
artifact with its 0.75 setting.

The five CI fixtures are stills from K2 Plus time-lapses. They show a visible
red filament tangle, three Benchy views at different stages, and a tall blue
part. The original ONNX fixture limit is 0.02, FP32 NCNN parity is 0.01, and
the INT8 host score tolerance is 0.03. The models must agree on each fixture's
decision at their respective thresholds. These frames exercise export and
inference regressions. Small dark fragments remain a known detection limit.

The verifier prints the FP32 and INT8 measurements as JSON in the build log.
Host CPUs can produce different scores for the same model. The packaged
manifest records the fixture names, tolerances and INT8 decisions so those
score differences do not change the release checksum.
