"""Make per-run contact sheets to review saved obstruction variants."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run", action="append", required=True)
    args = parser.parse_args()
    rows = [json.loads(line) for line in (args.dataset / "labels.jsonl").read_text().splitlines()]
    args.output.mkdir(parents=True, exist_ok=True)
    for run in args.run:
        originals = sorted((r for r in rows if r["run"] == run and r["label"] == 1
                            and r["recipe"] == "original" and r["split"] == "train"),
                           key=lambda r: r["source_image"])
        if not originals:
            raise ValueError(f"No training positives for {run}")
        chosen = [originals[i] for i in sorted({0, len(originals) // 2, len(originals) - 1})]
        by_source = defaultdict(dict)
        for row in rows:
            if row["run"] == run:
                by_source[row["source_image"]][row["recipe"]] = row
        recipes = ["original", *sorted(k for k in by_source[chosen[0]["source_image"]]
                                        if k != "original")]
        width, height, header = 640, 360, 30
        sheet = Image.new("RGB", (width * len(recipes), (height + header) * len(chosen)), "white")
        draw = ImageDraw.Draw(sheet)
        for y, source in enumerate(chosen):
            for x, recipe in enumerate(recipes):
                row = by_source[source["source_image"]][recipe]
                with Image.open(args.dataset / "images" / row["image"]) as image:
                    sheet.paste(image.convert("RGB"), (x * width, y * (height + header) + header))
                draw.text((x * width + 8, y * (height + header) + 7),
                          f"{recipe} | {source['source_image'].split('/')[-1]}", fill="black")
        sheet.save(args.output / f"{run}.jpg", quality=92)


if __name__ == "__main__":
    main()
