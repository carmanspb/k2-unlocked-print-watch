# Print Watch failed-print model

## Failed-print monitoring

Print Watch can check chamber images for signs of a failed print while the
printer is running. The model returns a single probability for the entire
image. It cannot identify the failure type or the affected object.

### Setup

Install the classifier-QAT INT8 model with the matching Print Watch and
application settings packages. The failed-print threshold defaults to 0.67.
The service checks a fresh second frame before notifying Klipper.
Failed-print monitoring is off by default. Enable it in the touchscreen
detection settings. Bed-debris detection has its own model and setting.

### Known limitation

A known small-fragment failure remains below threshold. On the fixed K2
Plus JPEG fixtures the red filament tangle scores 0.810 and the normal
Benchy scores 0.025 in host INT8 inference. The original FP32 control
scores 0.802 and 0.027 respectively at a default threshold of 0.75.
CI checks both variants. These individual images cannot establish
print-level reliability, alert timing or K2 Pro support.

### Model credits

The [MobileNetV4 model](../models/failed_print/mobilenetv4-640x360/README.md)
uses weights derived from PrintGuard Light by Oliver Bravery. The package
includes the [weights license](../models/failed_print/mobilenetv4-640x360/licenses/LICENSE.md)
and [third-party notices](../models/failed_print/mobilenetv4-640x360/licenses/THIRD_PARTY_NOTICES.md).
