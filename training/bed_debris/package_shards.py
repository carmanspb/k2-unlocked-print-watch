"""Create independent ZIP archives per capture run."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from training.bed_debris.archive_utils import read_jsonl, safe_image_path
from training.bed_debris.metrics import require_plate_controls
from training.bed_debris.virtual_passes import virtual_passes_jsonl


MAX_ARCHIVE_BYTES = 50 * 1024 * 1024


def write_entry(archive: ZipFile, name: str, data: bytes, level: int = 6) -> None:
    info = ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
    info.compress_type = ZIP_DEFLATED
    archive.writestr(info, data, compress_type=ZIP_DEFLATED, compresslevel=level)


def write_file_entry(archive: ZipFile, path: Path, name: str) -> None:
    write_entry(archive, name, path.read_bytes())


def selected_groups(labels: Path, index: Path) -> dict[tuple, list[str]]:
    index_rows = read_jsonl(index)
    by_image = {row["image"]: row for row in index_rows}
    included = {row["image"] for row in index_rows
                if row["usable"] and row.get("lighting") != "off"}
    labeled = {row["image"] for row in read_jsonl(labels)}
    if not labeled <= included:
        raise ValueError("A training label references an unusable or missing image")
    groups = defaultdict(list)
    for image in sorted(included):
        row = by_image[image]
        key = (row["split"], row["physical_plate_id"], row["plate"], row["kind"], row["run"])
        groups[key].append(image)
    return dict(groups)


def write_image_shard(path: Path, images: list[str], image_root: Path,
                      run_info: dict) -> None:
    with ZipFile(path, "w", compression=ZIP_DEFLATED, compresslevel=3) as archive:
        for image in images:
            archive.write(safe_image_path(image_root, image), "dataset/local-reports/" + image)
        write_entry(archive, "dataset/run-info/" + path.stem + ".json",
                    (json.dumps(run_info, indent=2) + "\n").encode(), level=3)
    if path.stat().st_size >= MAX_ARCHIVE_BYTES:
        path.unlink()
        raise ValueError(f"Archive exceeds 50 MiB: {path}")


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def package(labels: Path, smoke: Path, index: Path, runs: Path, rules: Path,
            plate_map: Path, image_root: Path, output_dir: Path,
            split_map: Path | None = None,
            visibility: Path | None = None) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    require_plate_controls(read_jsonl(labels))
    mapping = json.loads(plate_map.read_text())
    for row in read_jsonl(index):
        if row["physical_plate_id"] != mapping[row["kind"]][row["run"]]:
            raise ValueError(f'Physical plate mismatch: {row["image"]}')
    groups = selected_groups(labels, index)
    included = {image for images in groups.values() for image in images}
    smoke_images = {row["image"] for row in read_jsonl(smoke)}
    if not smoke_images <= included:
        raise ValueError("Smoke-test frame missing from packaged images")
    if visibility is not None:
        reviewed = json.loads(visibility.read_text())
        for run, window in reviewed.items():
            for name in ("first_visible_image", "last_safe_image"):
                if name in window and window[name] not in included:
                    raise ValueError(f"Reviewed {name} missing from packaged images: {run}")
    archives = []
    for (split, physical_plate, capture_plate, kind, run), images in sorted(groups.items()):
        cause = ("clear-bed" if run == capture_plate else f"clear-bed-{run}") if kind == "empty" else run
        path = output_dir / f"bed-debris-{split}-{physical_plate}-{cause}.zip"
        run_info = {"split": split, "physical_plate_id": physical_plate,
                    "capture_plate": capture_plate, "kind": kind,
                    "run": run, "images": images,
                    "expected_alarm": kind == "debris"}
        write_image_shard(path, images, image_root, run_info)
        archives.append({"file": path.name, "split": split,
                         "physical_plate_id": physical_plate, "capture_plate": capture_plate,
                         "kind": kind, "run": run, "images": len(images),
                         "bytes": path.stat().st_size, "sha256": file_digest(path)})
    filtered = [row for row in read_jsonl(index) if row["image"] in included]
    included_runs = set(groups)
    filtered_runs = [row for row in read_jsonl(runs)
                     if (row["split"], row["physical_plate_id"], row["plate"],
                         row["kind"], row["run"]) in included_runs]
    metadata = output_dir / "bed-debris-metadata.zip"
    with ZipFile(metadata, "w", compression=ZIP_DEFLATED, compresslevel=6) as archive:
        write_file_entry(archive, labels, "dataset/labels.jsonl")
        write_file_entry(archive, smoke, "dataset/alarm-smoke-test.jsonl")
        write_entry(archive, "dataset/runs.jsonl",
                    "".join(json.dumps(row) + "\n" for row in filtered_runs).encode())
        write_file_entry(archive, rules, "dataset/curation-rules.json")
        write_file_entry(archive, plate_map, "dataset/physical-plate-map.json")
        if split_map is not None:
            write_file_entry(archive, split_map, "dataset/split-map.json")
        if visibility is not None:
            write_file_entry(archive, visibility, "dataset/visibility-review.json")
        write_entry(archive, "dataset/images.jsonl",
                    "".join(json.dumps(row) + "\n" for row in filtered).encode())
        write_entry(archive, "dataset/virtual-passes.jsonl",
                    virtual_passes_jsonl(filtered))
    result = {"format": 1, "image_count": len(included), "archives": archives}
    with ZipFile(metadata, "a", compression=ZIP_DEFLATED) as archive:
        write_entry(archive, "dataset/shards.json",
                    (json.dumps(result, indent=2) + "\n").encode())
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("labels", "smoke-test", "index", "runs", "rules", "plate-map", "image-root", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--split-map", type=Path)
    parser.add_argument("--visibility", type=Path)
    args = parser.parse_args()
    result = package(args.labels, args.smoke_test, args.index, args.runs,
                     args.rules, args.plate_map, args.image_root, args.output_dir,
                     args.split_map, args.visibility)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
