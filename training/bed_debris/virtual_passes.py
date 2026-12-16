"""Describe included rising capture frames in bottom-to-top order."""

from __future__ import annotations

import json
from collections import defaultdict


def build_virtual_passes(index: list[dict]) -> list[dict]:
    captures: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for row in index:
        if row["usable"]:
            captures[(row["kind"], row["plate"], row["run"])].append(row)
    output = []
    for (kind, plate, run), rows in sorted(captures.items()):
        splits = {row["split"] for row in rows}
        physical_plates = {row["physical_plate_id"] for row in rows}
        if len(splits) != 1 or len(physical_plates) != 1:
            raise ValueError(f"Capture crosses a split or physical plate: {run}")
        captured = sorted(rows, key=lambda row: row["captured_utc"])
        for source_direction, sequence in (
            ("up", [row for row in captured if row["sweep"].startswith("up-")
                    and row.get("lighting") != "off"]),
        ):
            lighting = {row["lighting"] for row in sequence}
            if len(lighting) > 1:
                raise ValueError(f"Capture pass has mixed lighting: {run}/{source_direction}")
            for position, row in enumerate(sequence):
                output.append({
                    "capture_run": run, "capture_plate": plate,
                    "physical_plate_id": row["physical_plate_id"],
                    "kind": kind, "split": row["split"],
                    "virtual_pass": f"{run}/{source_direction}-light-{row['lighting']}",
                    "lighting": row["lighting"], "bottom_to_top_index": position,
                    "image": row["image"],
                })
    return output


def virtual_passes_jsonl(index: list[dict]) -> bytes:
    return "".join(json.dumps(row) + "\n" for row in build_virtual_passes(index)).encode()
