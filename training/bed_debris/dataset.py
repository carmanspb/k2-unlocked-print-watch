"""Load reviewed frames with the same preprocessing used for export."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


IMAGE_WIDTH = 640
IMAGE_HEIGHT = 360
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def image_transform(*, training: bool,
                    image_size: tuple[int, int] = (IMAGE_WIDTH, IMAGE_HEIGHT),
                    augmentation_profile: str = "baseline") -> transforms.Compose:
    width, height = image_size
    if width <= 0 or height <= 0:
        raise ValueError("Image width and height must be positive")
    if augmentation_profile not in {"baseline", "wide", "none"}:
        raise ValueError(f"Unknown augmentation profile: {augmentation_profile}")
    steps = [transforms.Resize((height, width))]
    if training and augmentation_profile != "none":
        if augmentation_profile == "wide":
            steps.extend((
                transforms.RandomApply((
                    transforms.RandomAffine(
                        degrees=1.5, translate=(0.015, 0.015),
                        scale=(0.98, 1.02), shear=(-1.0, 1.0),
                        interpolation=transforms.InterpolationMode.BILINEAR,
                    ),
                ), p=0.35),
                transforms.ColorJitter(
                    brightness=0.50, contrast=0.35,
                    saturation=0.85, hue=0.12,
                ),
                transforms.RandomGrayscale(p=0.2),
            ))
        else:
            steps.extend((
                transforms.ColorJitter(
                    brightness=0.35, contrast=0.25,
                    saturation=0.65, hue=0.08,
                ),
                transforms.RandomGrayscale(p=0.2),
            ))
    steps.extend((transforms.ToTensor(), transforms.Normalize(MEAN, STD)))
    return transforms.Compose(steps)


class AlarmFrames(Dataset):
    def __init__(self, labels: Path, image_root: Path, split: str, *, training: bool,
                 image_size: tuple[int, int] = (IMAGE_WIDTH, IMAGE_HEIGHT),
                 augmentation_profile: str = "baseline"):
        all_rows = [json.loads(line) for line in labels.read_text().splitlines()]
        self.rows = [row for row in all_rows
                     if row["split"] == split and row.get("lighting") != "off"]
        if not self.rows:
            raise ValueError(f"No frames for split {split}")
        self.image_root = image_root
        self.transform = image_transform(training=training, image_size=image_size,
                                         augmentation_profile=augmentation_profile)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        path = self.image_root / row["image"]
        with Image.open(path) as image:
            tensor = self.transform(image.convert("RGB"))
        return tensor, float(row["label"])
