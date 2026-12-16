"""Remove JPEG APP and comment segments without changing decoded pixels."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import shutil
from collections import Counter
from pathlib import Path

from PIL import Image

from training.bed_debris.stage_hf_dataset import digest, verify


def strip_jpeg(data: bytes) -> tuple[bytes, list[str]]:
    if not data.startswith(b"\xff\xd8"):
        raise ValueError("Not a JPEG")
    output = bytearray(data[:2])
    removed = []
    position = 2
    while position < len(data):
        start = position
        if data[position] != 0xFF:
            raise ValueError("Unexpected JPEG data before scan")
        while position < len(data) and data[position] == 0xFF:
            position += 1
        if position >= len(data):
            raise ValueError("Truncated JPEG marker")
        marker = data[position]
        position += 1
        if marker == 0xDA:  # Start of scan: preserve entropy-coded image data.
            output.extend(data[start:])
            return bytes(output), removed
        if marker in (0xD8, 0xD9, 0x01) or 0xD0 <= marker <= 0xD7:
            output.extend(data[start:position])
            continue
        if position + 2 > len(data):
            raise ValueError("Truncated JPEG segment length")
        length = int.from_bytes(data[position:position + 2], "big")
        end = position + length
        if length < 2 or end > len(data):
            raise ValueError("Invalid JPEG segment length")
        if 0xE0 <= marker <= 0xEF or marker == 0xFE:
            removed.append(f"APP{marker - 0xE0}" if marker != 0xFE else "COM")
        else:
            output.extend(data[start:end])
        position = end
    raise ValueError("JPEG has no scan")


def pixels_sha256(data: bytes) -> str:
    with Image.open(io.BytesIO(data)) as image:
        image.load()
        return hashlib.sha256(image.convert("RGB").tobytes()).hexdigest()


def scrub_dataset(source: Path, output: Path) -> dict[str, int]:
    verify(source)
    if output.exists():
        raise ValueError(f"Output already exists: {output}")
    shutil.copytree(source, output)
    provenance_path = output / "provenance.jsonl"
    rows = [json.loads(line) for line in provenance_path.read_text().splitlines()]
    removed = Counter()
    for row in rows:
        path = output / "images" / row["image"]
        before = path.read_bytes()
        after, segments = strip_jpeg(before)
        removed.update(segments)
        if before != after:
            if pixels_sha256(before) != pixels_sha256(after):
                raise ValueError(f"Pixels changed while stripping metadata: {path}")
            path.write_bytes(after)
        with Image.open(path) as image:
            image.load()
            if image.applist or image.info:
                raise ValueError(f"JPEG still has embedded metadata: {path}")
        row["sha256"] = digest(path)
    provenance_path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))
    manifest_path = output / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["provenance_sha256"] = digest(provenance_path)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    verify(output)
    return dict(removed)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(scrub_dataset(args.source, args.output), sort_keys=True))


if __name__ == "__main__":
    main()
