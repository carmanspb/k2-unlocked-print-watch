"""Bundle a reviewed dataset by capture run with its candidate input weights.

The bundle is local review material. Publishing weights requires a separate
license review of the initialization and any third-party materials used.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def digest(path: Path) -> str:
    sha = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def jsonl_bytes(rows: list[dict]) -> bytes:
    return "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows).encode()


def package(dataset: Path, plan: Path, weights: dict[str, Path], output: Path,
            model_provenance: Path | None = None,
            trained_weights: dict[str, Path] | None = None,
            training_config: Path | None = None) -> dict:
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Output must be empty: {output}")
    labels = read_jsonl(dataset / "labels.jsonl")
    declared_weights = json.loads(model_provenance.read_text()) if model_provenance else {}
    for name, source in weights.items():
        if model_provenance and declared_weights.get(name, {}).get("sha256") != digest(source):
            raise ValueError(f"Weight provenance checksum mismatch: {name}")
    provenance = read_jsonl(dataset / "provenance.jsonl")
    by_image = {row["image"]: row for row in provenance}
    if len(by_image) != len(provenance) or {r["image"] for r in labels} != set(by_image):
        raise ValueError("Labels and provenance do not match one-to-one")
    groups: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for row in labels:
        groups[(row["split"], row["physical_plate_id"], row["run"])].append(row)
    output.mkdir(parents=True)
    entries = []
    for (split, plate, run), rows in sorted(groups.items()):
        path = output / f"bed-debris-{split}-{plate}-{run}.zip"
        with ZipFile(path, "w", ZIP_DEFLATED, compresslevel=3) as archive:
            archive.writestr("labels.jsonl", jsonl_bytes(rows))
            archive.writestr("provenance.jsonl",
                             jsonl_bytes([by_image[row["image"]] for row in rows]))
            for row in sorted(rows, key=lambda x: x["image"]):
                relative = Path(row["image"])
                if relative.is_absolute() or ".." in relative.parts:
                    raise ValueError(f"Unsafe image path: {relative}")
                image = dataset / "images" / relative
                if digest(image) != by_image[row["image"]]["sha256"]:
                    raise ValueError(f"Image changed since dataset build: {relative}")
                archive.write(image, "images/" + relative.as_posix())
        entries.append({"file": path.name, "split": split, "plate": plate, "run": run,
                        "images": len(rows), "bytes": path.stat().st_size,
                        "sha256": digest(path)})
    weight_entries = []
    if weights:
        path = output / "input-weights.zip"
        with ZipFile(path, "w", ZIP_DEFLATED, compresslevel=3) as archive:
            for name, source in sorted(weights.items()):
                if not source.is_file() or "/" in name or ".." in name:
                    raise ValueError(f"Invalid weight input: {name}={source}")
                archive.write(source, "weights/" + name)
                weight_entries.append({"name": name, "source": str(source),
                                       "sha256": digest(source)})
        entries.append({"file": path.name, "role": "input_weights",
                        "bytes": path.stat().st_size, "sha256": digest(path)})
    trained_entries = []
    if trained_weights:
        path = output / "trained-weights.zip"
        with ZipFile(path, "w", ZIP_DEFLATED, compresslevel=3) as archive:
            for name, source in sorted(trained_weights.items()):
                if not source.is_file() or "/" in name or ".." in name:
                    raise ValueError(f"Invalid trained weight: {name}={source}")
                archive.write(source, "weights/" + name)
                trained_entries.append({"name": name, "sha256": digest(source)})
        entries.append({"file": path.name, "role": "trained_weights",
                        "bytes": path.stat().st_size, "sha256": digest(path)})
    metadata = output / "dataset-metadata.zip"
    with ZipFile(metadata, "w", ZIP_DEFLATED, compresslevel=6) as archive:
        for name in ("labels.jsonl", "provenance.jsonl", "summary.json"):
            archive.write(dataset / name, name)
        archive.write(plan, "controlled-plan.json")
        if model_provenance is not None:
            archive.write(model_provenance, "model-provenance.json")
        if training_config is not None:
            archive.write(training_config, "training-config.json")
        archive.writestr("input-weights.json", json.dumps(weight_entries, indent=2) + "\n")
        archive.writestr("trained-weights.json", json.dumps(trained_entries, indent=2) + "\n")
    entries.append({"file": metadata.name, "role": "metadata",
                    "bytes": metadata.stat().st_size, "sha256": digest(metadata)})
    result = {"status": json.loads((dataset / "summary.json").read_text())["status"],
              "dataset_images": len(labels), "run_archives": len(groups), "archives": entries}
    (output / "manifest.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-provenance", type=Path)
    parser.add_argument("--weight", action="append", default=[], metavar="NAME=PATH")
    parser.add_argument("--trained-weight", action="append", default=[], metavar="NAME=PATH")
    parser.add_argument("--training-config", type=Path)
    args = parser.parse_args()
    weights = {}
    for spec in args.weight:
        name, separator, value = spec.partition("=")
        if not separator or name in weights:
            raise ValueError(f"Expected unique NAME=PATH: {spec}")
        weights[name] = Path(value)
    trained_weights = {}
    for spec in args.trained_weight:
        name, separator, value = spec.partition("=")
        if not separator or name in trained_weights:
            raise ValueError(f"Expected unique NAME=PATH: {spec}")
        trained_weights[name] = Path(value)
    print(json.dumps(package(args.dataset, args.plan, weights, args.output,
                             args.model_provenance, trained_weights,
                             args.training_config), indent=2))


if __name__ == "__main__":
    main()
