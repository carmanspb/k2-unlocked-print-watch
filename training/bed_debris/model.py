"""Small image model with one obstruction-alarm output."""

from __future__ import annotations

from torch import nn
from torchvision.models import (
    mobilenet_v3_large,
    mobilenet_v3_small,
    shufflenet_v2_x1_0,
)


def create_model(*, pretrained: bool, pooling: str = "average",
                 architecture: str = "mobilenet_v3_small") -> nn.Module:
    if pretrained:
        raise ValueError("Only random initialization or an explicit checkpoint is supported")
    if pooling not in {"average", "maximum"}:
        raise ValueError(f"Unsupported pooling: {pooling}")
    if architecture == "mobilenet_v3_small":
        model = mobilenet_v3_small(weights=None)
    elif architecture == "mobilenet_v3_large":
        model = mobilenet_v3_large(weights=None)
    elif architecture == "shufflenet_v2_x1_0":
        model = shufflenet_v2_x1_0(weights=None)
    else:
        raise ValueError(f"Unsupported architecture: {architecture}")
    if architecture.startswith("mobilenet"):
        if pooling == "maximum":
            model.avgpool = nn.AdaptiveMaxPool2d(1)
        final = model.classifier[-1]
        model.classifier[-1] = nn.Linear(final.in_features, 1)
    else:
        if pooling != "average":
            raise ValueError("ShuffleNetV2 supports average pooling only")
        model.fc = nn.Linear(model.fc.in_features, 1)
    return model
