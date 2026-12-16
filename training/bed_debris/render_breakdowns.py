"""Render each sweep breakdown as a reviewable Markdown page."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from training.bed_debris.stage_hf_dataset import digest, verify


def render(dataset: Path) -> int:
    verify(dataset)
    manifest_path = dataset / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    pages = {}
    index = ["# Sweep breakdowns", "",
             "Each page lists the included frames and highlights the first positive labeled frame. Earlier excluded camera frames are not represented.", ""]
    current_recipe = None
    for relative in sorted(manifest["breakdowns_sha256"]):
        breakdown_path = dataset / relative
        item = json.loads(breakdown_path.read_text())
        if item["recipe"] != current_recipe:
            current_recipe = item["recipe"]
            index.extend((f"## {current_recipe}", "", "| Plate | Sweep | First labeled appearance |", "| --- | --- | --- |"))
        first = item["first_appearance"]
        lines = [f"# {item['run']}", "",
                 f"Plate: {item['plate_id']} — {item['plate_name']}", "",
                 f"Capture group: `{item['capture_group']}`; recipe: `{item['recipe']}`.", "",
                 f"First positive labeled frame: **{first or 'none (clear sweep)'}**.", "",
                 "This is the first appearance among included reviewed frames. Excluded camera frames are not shown. In a run with multiple objects, this marks the first visible obstruction.",
                 "", "| Frame | Label | Image |", "| --- | --- | --- |"]
        for frame in item["frames"]:
            name = frame["frame"]
            marker = " **← first appearance**" if frame["first_appearance"] else ""
            label = "obstruction" if frame["label"] else "clear"
            lines.append(f"| {name}{marker} | {label} | ![{name}]({name}) |")
        output = breakdown_path.with_suffix(".md")
        output.write_text("\n".join(lines) + "\n")
        pages[str(output.relative_to(dataset))] = digest(output)
        index.append(f"| {item['plate_id']} — {item['plate_name']} | [{item['run']}]({output.relative_to(dataset)}) | {first or 'clear'} |")
    index_path = dataset / "SWEEPS.md"
    index_path.write_text("\n".join(index) + "\n")
    manifest["breakdown_pages_sha256"] = pages
    manifest["sweep_index_sha256"] = digest(index_path)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    verify(dataset)
    return len(pages)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    args = parser.parse_args()
    print(f"Rendered {render(args.dataset)} sweep pages")


if __name__ == "__main__":
    main()
