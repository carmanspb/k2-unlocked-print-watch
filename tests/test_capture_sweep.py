import unittest
import io
import json
import tempfile
from pathlib import Path

from PIL import Image

from training.bed_debris.capture_sweep import capture_phase, check_ready, wait_for_lit_camera


class CaptureSafetyTest(unittest.TestCase):
    def test_frame_numbers_continue_across_motion_stages(self):
        class Printer:
            def gcode(self, script):
                pass

            def status(self):
                return {"print_stats": {"state": "standby"},
                        "toolhead": {"homed_axes": "xyz"},
                        "motion_report": {"live_position": [0, 0, 100]}}

            def frame(self):
                return b"\xff\xd8example\xff\xd9"

        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            with (output / "manifest.jsonl").open("w") as manifest:
                count = capture_phase(Printer(), output, manifest, "up-upper", 25, 300,
                                      "on", 0.001, "plate-01", "clear", start_index=7)
            self.assertGreaterEqual(count, 1)
            rows = [json.loads(line) for line in (output / "manifest.jsonl").read_text().splitlines()]
            self.assertEqual(rows[0]["file"], "frame-0008.jpg")
            self.assertEqual(rows[0]["sweep"], "up-upper")

    def test_waits_for_two_lit_camera_frames_before_motion(self):
        def jpeg(level):
            output = io.BytesIO()
            Image.new("L", (32, 32), level).save(output, format="JPEG")
            return output.getvalue()

        class Camera:
            def __init__(self):
                self.frames = iter([jpeg(25), jpeg(60), jpeg(25), jpeg(60), jpeg(60)])
                self.reads = 0

            def frame(self):
                self.reads += 1
                return next(self.frames)

        camera = Camera()
        wait_for_lit_camera(camera, timeout=2)
        self.assertEqual(camera.reads, 5)

    def test_ready_only_when_idle_homed_and_parked_at_bottom(self):
        status = {
            "toolhead": {"homed_axes": "xyz"},
            "print_stats": {"state": "standby"},
            "motion_report": {"live_position": [175, 340, 350, 0]},
        }
        check_ready(status, 350, 175, 340)
        for changed in (
            {"toolhead": {"homed_axes": "xy"}},
            {"print_stats": {"state": "printing"}},
            {"motion_report": {"live_position": [175, 100, 350, 0]}},
            {"motion_report": {"live_position": [175, 340, 100, 0]}},
        ):
            invalid = {**status, **changed}
            with self.subTest(changed=changed), self.assertRaises(RuntimeError):
                check_ready(invalid, 350, 175, 340)


if __name__ == "__main__":
    unittest.main()
