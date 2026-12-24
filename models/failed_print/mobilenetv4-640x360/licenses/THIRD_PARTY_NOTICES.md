# Third-party notices

## MobileNetV4 architecture and starting checkpoint

The architecture is `timm/mobilenetv4_conv_small.e3600_r256_in1k`, from
[PyTorch Image Models](https://huggingface.co/timm/mobilenetv4_conv_small.e3600_r256_in1k).
Its ImageNet starting checkpoint is Apache-2.0; the full license is in
[APACHE-2.0.txt](APACHE-2.0.txt). PrintGuard Light subsequently trained its
own weights from that checkpoint.

## Trained weights

PrintGuard Light trained weights: Copyright (C) 2026 Oliver Bravery. Credit
PrintGuard and Oliver Bravery. The weights came from
[`models/light/model.onnx`](https://github.com/oliverbravery/PrintGuard/tree/f7dd456c82339549a518c0ea171fedeec3602a87/models/light)
at commit `f7dd456c82339549a518c0ea171fedeec3602a87`, SHA-256
`068811f1e929406669c514fe4793c54f816ba6eaafb3f082185d463bab893a42`.
Their terms are in [LICENSE.md](LICENSE.md) and [AGPL-3.0.txt](AGPL-3.0.txt).

## K2 Unlocked adaptation

K2 Unlocked adaptation changed the ONNX input from `1×3×256×256` to `1×3×360×640` and changed
the spatial LogSumExp normalization from 64 to 240 feature locations. In the FP32 control the
trained parameter tensors, convolutional layers, and classifier weights are
unchanged. [adapt_printguard_weights.py](../../tools/adapt_printguard_weights.py) reproduces
the adaptation from the pinned source file.

## K2 Unlocked classifier adaptation (December 2026)

The INT8 variant uses a quantization-aware update to the final 1,280
classifier coefficients and NCNN 20261020 quantization. K2 Unlocked distributes this modified model, including the classifier
coefficients and INT8 weights, under [AGPL-3.0-only](AGPL-3.0.txt) with
the [PrintGuard attribution requirement](LICENSE.md). The exception for
unmodified weights does not apply. Copyright (C) 2026 Oliver Bravery
for the underlying PrintGuard Light weights.

For the corresponding source, open the commit associated with the CI
run or release in [K2 Unlocked Print Watch](https://github.com/carmanspb/k2-unlocked-print-watch).
Under `models/failed_print`, the original `model.onnx` and editable
`classifier-qat.json` supply the graph, weights and activation scales.
The README describes how to rebuild with the included export tools.