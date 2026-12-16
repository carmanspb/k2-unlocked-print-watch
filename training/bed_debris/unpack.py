"""Verify and extract independent bed-debris dataset archives."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def extract(archive_path: Path, output_dir: Path) -> None:
    with ZipFile(archive_path) as archive:
        if archive.testzip() is not None:
            raise ValueError(f"Corrupt archive: {archive_path}")
        for member in archive.namelist():
            path = PurePosixPath(member)
            if path.is_absolute() or ".." in path.parts or path.parts[0] != "dataset":
                raise ValueError(f"Unsafe archive member: {member}")
        archive.extractall(output_dir)


def unpack(archives_dir: Path, output_dir: Path) -> int:
    metadata = archives_dir / "bed-debris-metadata.zip"
    with ZipFile(metadata) as archive:
        manifest = json.loads(archive.read("dataset/shards.json"))
    for entry in manifest["archives"]:
        path = archives_dir / entry["file"]
        if sha256(path) != entry["sha256"]:
            raise ValueError(f"Checksum mismatch: {path.name}")
    extract(metadata, output_dir)
    for entry in manifest["archives"]:
        extract(archives_dir / entry["file"], output_dir)
    return manifest["image_count"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    count = unpack(args.archives_dir, args.output_dir)
    print(f"Extracted {count} JPEGs under {args.output_dir / 'dataset'}")


if __name__ == "__main__":
    main()
