"""Capture a K2 Plus bed sweep with an explicit physical plate identity.

The Z coordinates control capture motion only. They are not model inputs.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import threading
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageStat


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class Printer:
    def __init__(self, host: str, camera_host: str | None = None):
        self.host = host.rstrip("/")
        self.camera_host = (camera_host or host).rstrip("/")

    def get(self, path: str) -> dict:
        with urllib.request.urlopen(self.host + path, timeout=8) as response:
            return json.load(response)

    def gcode(self, script: str) -> None:
        request = urllib.request.Request(
            self.host + "/printer/gcode/script",
            data=json.dumps({"script": script}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=180) as response:
            json.load(response)

    def status(self) -> dict:
        return self.get("/printer/objects/query?toolhead&motion_report&print_stats")["result"]["status"]

    def light(self) -> float:
        status = self.get("/printer/objects/query?output_pin%20chamber_led")["result"]["status"]
        return float(status["output_pin chamber_led"]["value"])

    def set_light(self, value: float) -> None:
        self.gcode(f"SET_PIN PIN=chamber_led VALUE={value}")
        if abs(self.light() - value) > 0.01:
            raise RuntimeError("Chamber light did not reach requested state")

    def frame(self) -> bytes:
        with urllib.request.urlopen(self.camera_host + "/webcam/api/frame.jpeg?src=chamber", timeout=8) as response:
            frame = response.read()
        if not frame.startswith(b"\xff\xd8") or not frame.endswith(b"\xff\xd9"):
            raise RuntimeError("Camera returned an invalid JPEG")
        return frame


def check_ready(status: dict, bottom: float, park_x: float, park_y: float) -> None:
    if status["toolhead"]["homed_axes"] != "xyz":
        raise RuntimeError("Printer axes are not homed")
    if status["print_stats"]["state"] not in {"standby", "complete"}:
        raise RuntimeError("Printer is not idle")
    x, y, z = status["motion_report"]["live_position"][:3]
    if abs(x - park_x) > 1 or abs(y - park_y) > 1:
        raise RuntimeError(f"Head is at ({x:.1f}, {y:.1f}), outside requested park position")
    if abs(z - bottom) > 2:
        raise RuntimeError(f"Bed is at Z {z:.1f}, expected bottom Z {bottom:.1f}")


def wait_for_lit_camera(printer: Printer, *, timeout: float = 10.0) -> None:
    """Let auto exposure settle before motion and before saving any frames."""
    deadline = time.monotonic() + timeout
    consecutive = 0
    while time.monotonic() < deadline:
        with Image.open(io.BytesIO(printer.frame())) as image:
            mean_gray = ImageStat.Stat(image.convert("L").resize((160, 90))).mean[0]
        consecutive = consecutive + 1 if mean_gray >= 50.0 else 0
        if consecutive >= 2:
            return
        time.sleep(0.25)
    raise RuntimeError("Camera exposure did not settle after chamber light turned on")


def capture_phase(printer: Printer, output: Path, manifest, phase: str,
                  target: float, feed: float, lighting: str, period: float,
                  physical_plate_id: str, condition: str, start_index: int = 0,
                  physical_plate_name: str | None = None) -> int:
    failure: list[Exception] = []

    def move() -> None:
        try:
            printer.gcode(f"G90\nG1 Z{target:g} F{feed:g}\nM400")
        except Exception as error:
            failure.append(error)

    thread = threading.Thread(target=move)
    thread.start()
    count = 0
    try:
        while thread.is_alive() or count == 0:
            started = time.monotonic()
            status = printer.status()
            if status["print_stats"]["state"] not in {"standby", "complete"}:
                raise RuntimeError("Printer left idle state during capture")
            if status["toolhead"]["homed_axes"] != "xyz":
                raise RuntimeError("Printer lost its homed state")
            frame = printer.frame()
            name = f"frame-{start_index + count + 1:04d}.jpg"
            (output / name).write_bytes(frame)
            manifest.write(json.dumps({
                "file": name, "physical_plate_id": physical_plate_id,
                "physical_plate_name": physical_plate_name,
                "condition": condition, "sweep": phase, "lighting": lighting,
                "captured_utc": utc_now(), "bytes": len(frame),
                "z_audit_mm": status["motion_report"]["live_position"][2],
            }) + "\n")
            manifest.flush()
            count += 1
            time.sleep(max(0, period - (time.monotonic() - started)))
    finally:
        thread.join(timeout=180)
    if thread.is_alive():
        raise RuntimeError(f"{phase}: bed motion did not finish")
    if failure:
        raise RuntimeError(f"{phase}: motion failed: {failure[0]}")
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--printer-url", required=True)
    parser.add_argument("--camera-url", help="Camera service base URL when separate from Moonraker")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--physical-plate-id", required=True)
    parser.add_argument("--plate-registry", type=Path, required=True,
                        help="Path to plate-registry.json from the dataset")
    parser.add_argument("--condition", choices=("unreviewed", "clear", "obstructed"),
                        default="unreviewed")
    parser.add_argument("--park-x", type=float, required=True)
    parser.add_argument("--park-y", type=float, required=True)
    parser.add_argument("--bottom", type=float, default=350)
    parser.add_argument("--transition", type=float, default=100)
    parser.add_argument("--top", type=float, default=25)
    parser.add_argument("--period", type=float, default=0.4)
    parser.add_argument("--light-on-only", action="store_true",
                        help="Compatibility option; captures use light-on ascent only")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", args.physical_plate_id):
        parser.error("physical plate ID must contain only letters, numbers, _ and -")
    registry_path = args.plate_registry
    if not registry_path.is_file():
        parser.error(f"Plate registry not found: {registry_path}")
    registry = json.loads(registry_path.read_text())
    if args.physical_plate_id not in registry:
        parser.error(f"Unknown physical plate ID: {args.physical_plate_id}; update {registry_path} first")
    plate_name = registry[args.physical_plate_id]["name"]
    if not args.bottom > args.transition > args.top >= 0 or args.period <= 0:
        parser.error("Require bottom > transition > top >= 0 and period > 0")
    if args.output.exists():
        parser.error("Output folder already exists; captures must not overwrite a run")
    printer = Printer(args.printer_url, args.camera_url)
    check_ready(printer.status(), args.bottom, args.park_x, args.park_y)
    printer.frame()  # Fail before bed motion if the camera endpoint is unavailable.
    original_light = printer.light()
    args.output.mkdir(parents=True)
    (args.output / "capture.json").write_text(json.dumps({
        "printer": "K2 Plus", "physical_plate_id": args.physical_plate_id,
        "physical_plate_name": plate_name,
        "condition": args.condition, "started_utc": utc_now(),
        "camera": "chamber", "park_xy": [args.park_x, args.park_y],
        "capture_mode": "light-on-only",
        "motion_audit": {"bottom": args.bottom, "transition": args.transition,
                         "top": args.top},
    }, indent=2) + "\n")
    try:
        with (args.output / "manifest.jsonl").open("w") as manifest:
            printer.set_light(1)
            wait_for_lit_camera(printer)
            phases = (
                ("up-lower", args.transition, 900, "on"),
                ("up-upper", args.top, 300, "on"),
            )
            total = 0
            for phase, target, feed, light in phases:
                count = capture_phase(printer, args.output, manifest, phase,
                                      target, feed, light, args.period,
                                      args.physical_plate_id, args.condition,
                                      start_index=total, physical_plate_name=plate_name)
                total += count
                print(f"{phase}: {count} frames", flush=True)
            printer.gcode(f"G90\nG1 Z{args.bottom:g} F900\nM400")
    finally:
        printer.set_light(original_light)
    frames = [json.loads(line) for line in (args.output / "manifest.jsonl").read_text().splitlines()]
    (args.output / "breakdown.json").write_text(json.dumps({
        "physical_plate_id": args.physical_plate_id,
        "physical_plate_name": plate_name,
        "condition": args.condition,
        "first_appearance": None,
        "review_status": "clear" if args.condition == "clear" else "pending",
        "frames": [{"frame": row["file"], "first_appearance": False} for row in frames],
    }, indent=2) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
