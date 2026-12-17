# Print Watch failed-print model

## First release candidate (unpublished)

Print Watch can check chamber images for signs of a failed print while the
printer is running. The model returns a single probability for the entire
image. It cannot identify the failure type or the affected object.

### Setup

Install the failed-print model with the matching Print Watch service.
Failed-print monitoring is off by default. Enable it in the touchscreen
detection settings. Bed-debris detection has its own model and setting.

### Known limitation

The model missed a K2 Plus failure where small, dark fragments lay on a
mostly clear bed. The frame scored 0.104, below the default threshold of
0.75. A visible red filament tangle scored 0.802. These are individual
frame scores. The service requires a second high score to confirm an alert.

| K2 Plus frame | Failure probability | At the default threshold |
| --- | ---: | --- |
| Red filament tangle | 0.802 | Above |
| Later failure with dark fragments | 0.104 | Below, missed failure |
| Normal Benchy | 0.027 | Below, expected |

The original ONNX model and the NCNN export reproduced all three scores.
CI checks that the scores stay consistent, including the known miss. These
three frames cannot establish detection reliability or K2 Pro support.

### Model credits

The [MobileNetV4 model](../models/failed_print/mobilenetv4-640x360/README.md)
uses weights derived from PrintGuard Light by Oliver Bravery. The package
includes the [weights license](../models/failed_print/mobilenetv4-640x360/licenses/LICENSE.md)
and [third-party notices](../models/failed_print/mobilenetv4-640x360/licenses/THIRD_PARTY_NOTICES.md).
