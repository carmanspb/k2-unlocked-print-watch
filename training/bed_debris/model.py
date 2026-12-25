"""Small image model with one obstruction-alarm output."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import (
    mobilenet_v3_large,
    mobilenet_v3_small,
    shufflenet_v2_x1_0,
)


def _mask_parked_head(image):
    if image.shape[-2:] != (360, 640):
        raise ValueError("The parked-head mask requires a 640x360 image")
    # Fixed normalized zero removes every dependency on current pixels in the
    # rear-head rectangle. It is independent of the current image's statistics.
    excluded = F.pad(image[:, :, :96, 384:], (384, 0, 0, 264))
    return image - excluded


class GuardedBedModel(nn.Module):
    """Bound a learned empty-bed filter by the selected parent model's score."""

    def __init__(self, parent: nn.Module, *, plate_filter: bool = False,
                 spatial_filter: bool = False, parked_head_mask: bool = False):
        super().__init__()
        self.features = parent.features
        self.avgpool = parent.avgpool
        self.classifier = parent.classifier
        self.empty_filter = nn.Linear(parent.classifier[-1].in_features, 1)
        self.plate_filter = (nn.Linear(parent.classifier[-1].in_features, 1)
                             if plate_filter else None)
        self.spatial_filter = SpatialEvidenceHead() if spatial_filter else None
        self.parked_head_mask = parked_head_mask

    def forward(self, image):
        if self.parked_head_mask:
            image = _mask_parked_head(image)
        if self.spatial_filter is None:
            features = self.features(image)
            spatial_score = None
        else:
            # Branch before the last pointwise convolution and global pooling.
            # The evidence head combines features at one location before taking
            # a maximum, instead of mixing maxima from unrelated image regions.
            for block in self.features[:-1]:
                image = block(image)
            spatial_score = self.spatial_filter(image)
            features = self.features[-1](image)
        pooled = torch.flatten(self.avgpool(features), 1)
        hidden = self.classifier[:-1](pooled)
        score = torch.minimum(self.classifier[-1](hidden), self.empty_filter(hidden))
        if self.plate_filter is not None:
            score = torch.minimum(score, self.plate_filter(hidden))
        if spatial_score is not None:
            score = torch.minimum(score, spatial_score)
        return score


class SpatialEvidenceHead(nn.Sequential):
    """One local obstruction map, reduced to the existing single-logit output."""

    def __init__(self):
        super().__init__(
            nn.Conv2d(96, 64, 3, padding=1),
            nn.Hardswish(),
            nn.Conv2d(64, 1, 1),
            nn.AdaptiveMaxPool2d(1),
            nn.Flatten(1),
        )


class SpatialBedModel(nn.Module):
    """One masked-image encoder and one spatial obstruction output."""

    def __init__(self, parent: nn.Module):
        super().__init__()
        self.features = nn.Sequential(*list(parent.features.children())[:-1])
        self.head = SpatialEvidenceHead()

    def forward(self, image):
        return self.head(self.features(_mask_parked_head(image)))


class SpatialBedRoiModel(SpatialBedModel):
    """Same spatial model with the fixed rear-bed boundary selected at Z30."""

    def __init__(self, parent: nn.Module):
        super().__init__(parent)
        # Two straight segments five pixels above the reviewed rear plate edge.
        # This is fixed camera geometry, independent of live pixels or Z input.
        x = torch.arange(640, dtype=torch.float32)
        boundary = torch.where(x <= 322, 100 - 47 * x / 322,
                               53 + 52 * (x - 322) / 318)
        keep = torch.arange(360)[:, None] >= boundary[None, :]
        self.register_buffer("input_mask", keep.float()[None, None], persistent=False)

    def forward(self, image):
        if image.shape[-2:] != (360, 640):
            raise ValueError("The rear-bed mask requires a 640x360 image")
        return self.head(self.features(image * self.input_mask))


def create_model(*, pretrained: bool, pooling: str = "average",
                 architecture: str = "mobilenet_v3_small") -> nn.Module:
    if pretrained:
        raise ValueError("Only random initialization or an explicit checkpoint is supported")
    if pooling not in {"average", "maximum"}:
        raise ValueError(f"Unsupported pooling: {pooling}")
    bed_roi_mask = architecture == "mobilenet_v3_small_spatial_bed_roi"
    standalone_spatial = architecture == "mobilenet_v3_small_spatial_masked" or bed_roi_mask
    if standalone_spatial and pooling != "maximum":
        raise ValueError("The spatial-only model requires maximum pooling")
    parked_head_mask = architecture == "mobilenet_v3_small_guarded_spatial_masked"
    spatial_filter = architecture == "mobilenet_v3_small_guarded_spatial" or parked_head_mask
    plate_filter = architecture == "mobilenet_v3_small_guarded_plate" or spatial_filter
    guarded = architecture == "mobilenet_v3_small_guarded" or plate_filter
    if guarded or standalone_spatial:
        architecture = "mobilenet_v3_small"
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
    if standalone_spatial:
        return SpatialBedRoiModel(model) if bed_roi_mask else SpatialBedModel(model)
    return (GuardedBedModel(model, plate_filter=plate_filter,
                            spatial_filter=spatial_filter,
                            parked_head_mask=parked_head_mask) if guarded else model)
