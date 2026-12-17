# Print Watch failed-print model

## First release candidate (unpublished)

Print Watch can check chamber images for signs of a failed print while the
printer is running. The model returns a single probability for the entire
image. It cannot identify the failure type or the affected object.

### Setup

Install the failed-print model with the matching Print Watch service.
Failed-print monitoring is off by default. Enable it in the touchscreen
detection settings. Bed-debris detection has its own model and setting.

### Verification and limits

The NCNN export matched the ONNX reference on three K2 Plus images.
One failure image scored 0.802 and the other scored 0.104. The second
score falls below the default 0.75 threshold. The normal image scored
0.027. These samples check conversion accuracy only. They do not establish
how reliably the model detects failed prints or whether it works on K2 Pro.

### Model credits

The [MobileNetV4 model](../models/failed_print/mobilenetv4-640x360/README.md)
uses weights derived from PrintGuard Light by Oliver Bravery. The package
includes the [weights license](../models/failed_print/mobilenetv4-640x360/licenses/LICENSE.md)
and [third-party notices](../models/failed_print/mobilenetv4-640x360/licenses/THIRD_PARTY_NOTICES.md).
