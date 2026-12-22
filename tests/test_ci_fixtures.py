"""Check the published fixture archive before CI uses it for model parity."""

import hashlib
import io
import json
import unittest
import zipfile
from pathlib import Path

from PIL import Image


MODEL_DIR = Path(__file__).resolve().parents[1] / "models" / "bed_debris"


class CiFixtureTests(unittest.TestCase):
    def test_archive_integrity_and_alarm_sequence(self):
        outer = json.loads((MODEL_DIR / "manifest.json").read_text())["ci_fixtures"]
        path = MODEL_DIR / outer["path"]
        self.assertEqual(path.stat().st_size, outer["bytes"])
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), outer["sha256"])

        with zipfile.ZipFile(path) as archive:
            self.assertIsNone(archive.testzip())
            manifest = json.loads(archive.read("manifest.json"))
            expected = json.loads(archive.read("expected-results.json"))
            width, height = manifest["image_size"]
            self.assertEqual(len(manifest["sequences"]), len(expected["sequences"]))
            self.assertEqual({s["physical_plate_id"] for s in manifest["sequences"] if s["physical_plate_id"] is not None},
                             {f"plate-{n:02d}" for n in range(1, 6)})
            frame_count = alarm_count = raw_count = 0
            for sequence, results in zip(manifest["sequences"], expected["sequences"]):
                self.assertEqual(sequence["id"], results["id"])
                self.assertEqual(len(sequence["frames"]), len(results["frames"]))
                previous_high = alarmed = False
                alarm_frame = None
                for frame, result in zip(sequence["frames"], results["frames"]):
                    self.assertEqual(frame["path"], result["path"])
                    data = archive.read(frame["path"])
                    self.assertEqual(hashlib.sha256(data).hexdigest(), frame["sha256"])
                    if Path(frame["path"]).suffix == ".nv12":
                        self.assertEqual(len(data), width * height * 3 // 2)
                        self.assertLessEqual(
                            abs(result["ncnn_score"] - result["native_score"]),
                            expected["recommended_abs_score_tolerance"])
                        raw_count += 1
                    else:
                        with Image.open(io.BytesIO(data)) as image:
                            self.assertEqual(image.size, (width, height))
                            self.assertEqual(image.mode, "RGB")
                            self.assertFalse(image.applist)
                            self.assertFalse(image.info)
                    self.assertLessEqual(
                        abs(result["pytorch_logit"] - result["ncnn_logit"]),
                        expected["recommended_abs_logit_tolerance"])
                    self.assertLessEqual(
                        abs(result["pytorch_score"] - result["ncnn_score"]),
                        expected["recommended_abs_score_tolerance"])
                    high = result["pytorch_score"] >= expected["threshold"]
                    self.assertEqual(high, result["above_threshold"])
                    self.assertEqual(high, result["ncnn_score"] >= expected["threshold"])
                    event = high and previous_high and not alarmed
                    self.assertEqual(event, result["alarm_event"])
                    if event:
                        alarmed = True
                        alarm_frame = frame["path"]
                        alarm_count += 1
                    previous_high = high
                    frame_count += 1
                self.assertEqual(alarm_frame, results["alarm_on_frame"])
            cryogrip = next(s for s in expected["sequences"] if s["id"] == "clear-cryogrip-monitored-rise")
            self.assertEqual(len(cryogrip["frames"]), 1)
            self.assertFalse(cryogrip["frames"][0]["above_threshold"])
            worn = next(s for s in expected["sequences"] if s["id"] == "clear-worn-cryogrip-held-out")
            self.assertEqual([r["above_threshold"] for r in worn["frames"]], [False, True])
            self.assertTrue(all(Path(r["path"]).suffix == ".nv12" for r in worn["frames"]))
            self.assertIsNone(worn["alarm_on_frame"])
            self.assertEqual(raw_count, 2)
            self.assertEqual(frame_count, 28)
            self.assertEqual(alarm_count, 4)


if __name__ == "__main__":
    unittest.main()
