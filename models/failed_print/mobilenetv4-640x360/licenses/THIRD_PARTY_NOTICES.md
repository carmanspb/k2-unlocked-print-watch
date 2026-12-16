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
the spatial LogSumExp normalization from 64 to 240 feature locations. The
trained parameter tensors, convolutional layers, and classifier weights are
unchanged. [adapt_printguard_weights.py](../../../../training/failed_print/adapt_printguard_weights.py) reproduces
the adaptation from the pinned source file.
