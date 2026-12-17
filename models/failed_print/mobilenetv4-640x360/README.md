# Failed-print MobileNetV4 (640×360)

This is a MobileNetV4-Conv-Small image classifier. The **architecture comes
from timm**; the **trained weights come from PrintGuard Light** by Oliver
Bravery. We adapted the ONNX export to use the full 640×360 chamber image and
corrected the spatial-pooling normalization for its 12×20 feature map. The
trained parameter tensors were not changed or fine-tuned. The exact source,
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

The **Verify failed-print model** workflow checks the source and fixture hashes,
converts the ONNX model to NCNN with pinned pnnx, and compares all fixture scores
against ONNX Runtime. The uploaded artifact contains `failed-print.param`,
`failed-print.bin`, the verification manifest, and the license and attribution
files. Its NCNN blobs are `in0` and `out0`. The output is a failure probability.

The expected score of 0.104 for `black-failure.jpg` records a known false
negative at the default 0.75 threshold. The regression check allows an
absolute difference of 0.02 from the recorded ONNX score. The parity check
allows 0.01 between NCNN and ONNX. A passing run can reproduce a missed
failure. See the [fixture results](../../../docs/failed-print-release-notes.md#known-limitation).
