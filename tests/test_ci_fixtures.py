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
        model = json.loads((MODEL_DIR / "manifest.json").read_text())
        outer = model["ci_fixtures"]
        path = MODEL_DIR / outer["path"]
        self.assertEqual(path.stat().st_size, outer["bytes"])
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), outer["sha256"])
        with zipfile.ZipFile(path) as archive:
            self.assertIsNone(archive.testzip())
            manifest = json.loads(archive.read("manifest.json"))
            expected = json.loads(archive.read("expected-results.json"))
            self.check_model_identity(model, manifest, expected)
            self.assertEqual(len(manifest["sequences"]), 25)
            self.assertEqual(len(manifest["sequences"]), len(expected["sequences"]))
            self.assertEqual({s["physical_plate_id"] for s in manifest["sequences"]
                              if s["physical_plate_id"] is not None},
                             {f"plate-{n:02d}" for n in range(1, 6)})
            counts = [self.check_sequence(archive, s, r, manifest["image_size"], expected)
                      for s, r in zip(manifest["sequences"], expected["sequences"])]
            self.assertEqual(sum(c[0] for c in counts), 113)
            self.assertEqual(sum(c[1] for c in counts), 5)

    def check_model_identity(self, model, manifest, expected):
        for key, artifact in (("checkpoint_sha256", "checkpoint"),
                              ("ncnn_weights_sha256", "ncnn_weights"),
                              ("ncnn_graph_sha256", "ncnn_graph")):
            self.assertEqual(manifest[key], model["artifacts"][artifact]["sha256"])
        self.assertEqual(expected["checkpoint_sha256"], manifest["checkpoint_sha256"])
        self.assertEqual(expected["native_checkpoint_sha256"],
                         model["native_reference_checkpoint_sha256"])

    def check_sequence(self, archive, sequence, results, size, expected):
        self.assertEqual(sequence["id"], results["id"])
        self.assertEqual(len(sequence["frames"]), len(results["frames"]))
        previous_high = alarmed = False
        alarm_frame = None
        for frame, result in zip(sequence["frames"], results["frames"]):
            self.check_frame(archive, frame, result, size, expected)
            high = result["pytorch_score"] >= expected["threshold"]
            self.assertEqual(high, result["above_threshold"])
            self.assertEqual(high, result["ncnn_score"] >= expected["threshold"])
            event = high and previous_high and not alarmed
            self.assertEqual(event, result["alarm_event"])
            if event:
                alarmed = True
                alarm_frame = frame["path"]
            previous_high = high
        self.assertEqual(alarm_frame, results["alarm_on_frame"])
        return len(sequence["frames"]), int(alarmed)

    def check_frame(self, archive, frame, result, size, expected):
        self.assertEqual(frame["path"], result["path"])
        data = archive.read(frame["path"])
        self.assertEqual(hashlib.sha256(data).hexdigest(), frame["sha256"])
        with Image.open(io.BytesIO(data)) as image:
            self.assertEqual(image.size, tuple(size))
            self.assertEqual(image.mode, "RGB")
            self.assertIn(image.format, {"JPEG", "PNG"})
            self.assertFalse(image.applist if image.format == "JPEG" else image.text)
            self.assertFalse(image.info)
        if "native_score" in result:
            self.assertLessEqual(abs(result["ncnn_score"] - result["native_score"]),
                                 expected["recommended_abs_score_tolerance"])
        self.assertLessEqual(abs(result["pytorch_logit"] - result["ncnn_logit"]),
                             expected["recommended_abs_logit_tolerance"])
        self.assertLessEqual(abs(result["pytorch_score"] - result["ncnn_score"]),
                             expected["recommended_abs_score_tolerance"])

    def test_existing_clear_cryogrip_regressions_remain(self):
        with zipfile.ZipFile(MODEL_DIR / "ci-fixtures.zip") as archive:
            expected = json.loads(archive.read("expected-results.json"))
        sequences = {s["id"]: s for s in expected["sequences"]}
        monitored = sequences["clear-cryogrip-monitored-rise"]
        self.assertEqual(len(monitored["frames"]), 1)
        self.assertFalse(monitored["frames"][0]["above_threshold"])
        worn = sequences["clear-worn-cryogrip-held-out"]
        self.assertEqual([r["above_threshold"] for r in worn["frames"]], [False, False])
        self.assertTrue(all(Path(r["path"]).suffix == ".png" and "native_score" in r
                            for r in worn["frames"]))
        self.assertIsNone(worn["alarm_on_frame"])

    def test_added_clear_failures_and_full_rise_have_no_alarm(self):
        with zipfile.ZipFile(MODEL_DIR / "ci-fixtures.zip") as archive:
            expected = json.loads(archive.read("expected-results.json"))
        sequences = {s["id"]: s for s in expected["sequences"]}
        for name in ("clear-creality-repeat-02-start", "clear-creality-repeat-02-later",
                     "clear-creality-repeat-01-later", "clear-creality-dim-warm"):
            self.assertIsNone(sequences[name]["alarm_on_frame"])
            self.assertTrue(all(not f["above_threshold"] for f in sequences[name]["frames"]))
        saved = [s for name, s in sequences.items() if name.startswith("clear-saved-")]
        self.assertEqual(len(saved), 8)
        self.assertTrue(all(s["alarm_on_frame"] is None for s in saved))
        fresh = sequences["clear-creality-fresh-rise"]
        self.assertEqual(len(fresh["frames"]), 25)
        self.assertIsNone(fresh["alarm_on_frame"])
        self.assertTrue(all(not f["above_threshold"] for f in fresh["frames"]))
        control = sequences["debris-worn-control"]
        self.assertEqual(control["alarm_on_frame"], control["frames"][1]["path"])

    def test_post_print_alert_and_sampled_rise_have_no_confirmed_alarm(self):
        with zipfile.ZipFile(MODEL_DIR / "ci-fixtures.zip") as archive:
            expected = json.loads(archive.read("expected-results.json"))
            manifest = json.loads(archive.read("manifest.json"))
        sequences = {s["id"]: s for s in expected["sequences"]}
        alert = sequences["clear-cryogrip-post-print-alert"]
        self.assertEqual(len(alert["frames"]), 2)
        self.assertTrue(all(not f["above_threshold"] for f in alert["frames"]))
        self.assertIsNone(alert["alarm_on_frame"])
        rise = sequences["clear-cryogrip-post-print-rise"]
        self.assertEqual(len(rise["frames"]), 30)
        self.assertIsNone(rise["alarm_on_frame"])
        self.assertEqual([f["frame"] for f in rise["frames"] if f["above_threshold"]],
                         ["frame-0007.png", "frame-0030.png"])
        self.assertTrue(all("native_score" in f for f in alert["frames"] + rise["frames"]))
        metadata = next(s for s in manifest["sequences"] if s["id"] == rise["id"])
        active = [f["inspection_active_after_capture"] for f in metadata["frames"]]
        self.assertEqual(active, [True] * 29 + [False])


if __name__ == "__main__":
    unittest.main()
