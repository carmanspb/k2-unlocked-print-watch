"""Stage YOLO boxes as image-level review candidates without inventing negatives."""
import argparse
import json
from pathlib import Path
import re

from .pipeline import CLASSES

SKZ_IDS = {3: "spaghetti", 4: "stringing", 5: "under_extrusion"}


def convert(images_dir, labels_dir, source, contributor, printer, camera, sequence_pattern, accepted):
    pattern = re.compile(sequence_pattern)
    rows = []
    for image in sorted(Path(images_dir).rglob("*")):
        if image.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
            continue
        relative = image.relative_to(images_dir)
        annotation = Path(labels_dir) / relative.with_suffix(".txt")
        if not annotation.is_file():
            raise FileNotFoundError(f"Missing annotation for {image}: {annotation}")
        match = pattern.search(image.stem)
        if not match:
            raise ValueError(f"Cannot determine print sequence from {image.name}")
        boxes = []
        for line in annotation.read_text().splitlines():
            if not line.strip():
                continue
            fields = line.split()
            if len(fields) != 5:
                raise ValueError(f"Invalid YOLO annotation: {annotation}: {line}")
            class_id = int(fields[0])
            coords = [float(v) for v in fields[1:]]
            if any(not 0 <= v <= 1 for v in coords):
                raise ValueError(f"Out-of-range YOLO box: {annotation}: {line}")
            boxes.append({"class_id": class_id, "class": SKZ_IDS.get(class_id), "xywh": coords})
        observed = {b["class"] for b in boxes if b["class"]}
        labels = {c: (1 if c in accepted and c in observed else None) for c in CLASSES}
        rows.append({"image": str(image.resolve()), "source": source,
                     "contributor": contributor, "printer": printer, "camera": camera,
                     "sequence": match.group(1), "labels": labels,
                     "license_ok": False, "box_candidates": boxes,
                     "review": "Unreviewed YOLO conversion; empty boxes are unknown, not healthy"})
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--images-dir", type=Path, required=True)
    p.add_argument("--labels-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--source", choices=["skz_platform"], required=True)
    p.add_argument("--contributor", required=True)
    p.add_argument("--printer", required=True)
    p.add_argument("--camera", required=True)
    p.add_argument("--sequence-regex", default=r"^(.*?)__[0-9a-f]+-frame_\d+$")
    p.add_argument("--accept-class", action="append", choices=SKZ_IDS.values(), default=[])
    args = p.parse_args()
    rows = convert(args.images_dir, args.labels_dir, args.source, args.contributor,
                   args.printer, args.camera, args.sequence_regex, set(args.accept_class))
    args.output.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"Staged {len(rows)} images for review; no negative labels were inferred")

if __name__ == "__main__": main()
