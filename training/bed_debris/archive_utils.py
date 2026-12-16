"""Shared path checks for portable dataset archives."""

from __future__ import annotations

import json
from pathlib import Path, PurePosixPath


MIN_MEAN_GRAY = 40.0
MIN_STD_GRAY = 5.0


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def safe_image_path(root: Path, image: str) -> Path:
    relative = PurePosixPath(image)
    if relative.is_absolute() or ".." in relative.parts or not image.endswith(".jpg"):
        raise ValueError(f"Unsafe image path: {image}")
    source = root.joinpath(*relative.parts)
    if not source.is_file():
        raise FileNotFoundError(source)
    return source
