"""Check portable model fixtures, eligibility, scope and measured references."""

import hashlib
import io
import json
import math
import statistics
import unittest
import zipfile
from pathlib import Path

from PIL import Image


MODEL_DIR = Path(__file__).resolve().parents[1] / "models" / "bed_debris"
HISTORICAL_IMAGE_SET = "d6d7dbf5773181d68012bb896ffc53e12e9baa1a1bdec6d8c27e6428b45d42c2"
HISTORICAL_POSITIVES = {"debris-cryogrip", "debris-worn-cryogrip", "debris-pey",
                        "debris-peo", "debris-worn-control"}
LIVE_CASES = {"debris-pink-relocated-live", "debris-white-live",
              "debris-intermittent-live"}


class CiFixtureTests(unittest.TestCase):
    def read_metadata(self):
        with zipfile.ZipFile(MODEL_DIR / "ci-fixtures.zip") as archive:
            return (json.loads(archive.read("manifest.json")),
                    json.loads(archive.read("expected-results.json")))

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
            self.assertEqual(len(manifest["sequences"]), 32)
            self.assertEqual(manifest["sequence_count"], 32)
            self.assertEqual(len(manifest["sequences"]), len(expected["sequences"]))
            self.assertEqual({s["physical_plate_id"] for s in manifest["sequences"]
                              if s["physical_plate_id"] is not None},
                             {f"plate-{n:02d}" for n in range(1, 6)})
            counts = [self.check_sequence(archive, s, r, manifest["image_size"], expected, manifest)
                      for s, r in zip(manifest["sequences"], expected["sequences"])]
            self.assertEqual(sum(c[0] for c in counts), 127)
            self.assertEqual(manifest["frame_count"], 127)
            self.assertEqual(sum(c[1] for c in counts), 9)

    def check_model_identity(self, model, manifest, expected):
        for key, artifact in (("checkpoint_sha256", "checkpoint"),
                              ("ncnn_weights_sha256", "ncnn_weights"),
                              ("ncnn_graph_sha256", "ncnn_graph")):
            self.assertEqual(manifest[key], model["artifacts"][artifact]["sha256"])
        self.assertEqual(expected["checkpoint_sha256"], manifest["checkpoint_sha256"])
        self.assertEqual(expected["native_checkpoint_sha256"],
                         model["native_reference_checkpoint_sha256"])
        self.assertEqual(expected["threshold"], 0.75)
        self.assertEqual(expected["consecutive_frames"], 2)
        self.assertEqual(expected["recommended_abs_logit_tolerance"], 0.05)
        self.assertEqual(expected["recommended_abs_score_tolerance"], 0.01)

    def check_sequence(self, archive, sequence, results, size, expected, manifest):
        self.assertEqual(sequence["id"], results["id"])
        self.assertEqual(len(sequence["frames"]), len(results["frames"]))
        streak = 0
        alarm_frame = None
        for frame, result in zip(sequence["frames"], results["frames"]):
            self.check_frame(archive, frame, result, size, expected, manifest)
            self.assertIsInstance(frame["inspection_eligible"], bool)
            self.assertEqual(frame["inspection_eligible"], result["inspection_eligible"])
            high = result["pytorch_score"] >= expected["threshold"]
            self.assertEqual(high, result["above_threshold"])
            self.assertEqual(high, result["ncnn_score"] >= expected["threshold"])
            streak = streak + 1 if frame["inspection_eligible"] and high else 0
            event = streak == expected["consecutive_frames"] and alarm_frame is None
            self.assertEqual(event, result["alarm_event"])
            if event:
                alarm_frame = frame["path"]
        self.assertEqual(alarm_frame, results["alarm_on_frame"])
        if any(f["visible_obstruction"] for f in sequence["frames"]):
            self.assertIsNotNone(alarm_frame, sequence["id"])
        else:
            self.assertIsNone(alarm_frame, sequence["id"])
        return len(sequence["frames"]), int(alarm_frame is not None)

    def check_frame(self, archive, frame, result, size, expected, manifest):
        self.assertEqual(frame["path"], result["path"])
        data = archive.read(frame["path"])
        self.assertEqual(hashlib.sha256(data).hexdigest(), frame["sha256"])
        with Image.open(io.BytesIO(data)) as image:
            self.assertEqual(image.size, tuple(size))
            self.assertEqual(image.mode, "RGB")
            self.assertIn(image.format, {"JPEG", "PNG"})
            self.assertFalse(image.applist if image.format == "JPEG" else image.text)
            self.assertFalse(image.info)
            self.assertEqual(hashlib.sha256(image.tobytes()).hexdigest(),
                             frame["decoded_rgb_sha256"])
        for key in ("pytorch_logit", "ncnn_logit", "pytorch_score", "ncnn_score"):
            self.assertTrue(math.isfinite(result[key]))
        self.assertLessEqual(abs(result["pytorch_logit"] - result["ncnn_logit"]),
                             expected["recommended_abs_logit_tolerance"])
        self.assertLessEqual(abs(result["pytorch_score"] - result["ncnn_score"]),
                             expected["recommended_abs_score_tolerance"])
        if "native_score" in result:
            self.check_native_reference(frame, result, expected, manifest)
        if "historical_native_reference" in result:
            self.assertTrue(math.isfinite(result["historical_native_reference"]["score"]))
            self.assertIn("not a current-candidate", result["historical_native_reference"]["scope"])

    def check_native_reference(self, frame, result, expected, manifest):
        self.assertLessEqual(abs(result["ncnn_score"] - result["native_score"]),
                             expected["recommended_abs_score_tolerance"])
        reference = result["native_reference"]
        self.assertEqual(reference["weights_sha256"], manifest["ncnn_weights_sha256"])
        self.assertEqual(reference["graph_sha256"], manifest["ncnn_graph_sha256"])
        self.assertEqual(reference["qualification_checkpoint_sha256"],
                         expected["native_checkpoint_sha256"])
        self.assertEqual(reference["decoded_rgb_sha256"], frame["decoded_rgb_sha256"])
        measurements = reference["measurements"]
        self.assertTrue(measurements)
        self.assertAlmostEqual(statistics.mean(m["score"] for m in measurements),
                               result["native_score"], places=12)
        for measurement in measurements:
            self.assertIn(measurement["kind"], {"idle_printer_benchmark", "deployed_runner_alarm_input"})
            self.assertEqual(len(measurement["source_sha256"]), 64)
            self.assertTrue(math.isfinite(measurement["score"]))

    def test_all_historical_image_bytes_and_positive_cases_remain(self):
        manifest, expected = self.read_metadata()
        preserved = [f for s in manifest["sequences"] for f in s["frames"]
                     if f["preserved_historical_image"]]
        self.assertEqual(len(preserved), 113)
        digest = hashlib.sha256("".join(f["path"] + "\0" + f["sha256"] + "\n"
                                       for f in sorted(preserved, key=lambda f: f["path"])).encode()).hexdigest()
        self.assertEqual(digest, HISTORICAL_IMAGE_SET)
        self.assertEqual(manifest["preserved_historical_images_sha256"], HISTORICAL_IMAGE_SET)
        results = {s["id"]: s for s in expected["sequences"]}
        self.assertTrue(HISTORICAL_POSITIVES.issubset(results))
        self.assertTrue(all(results[name]["alarm_on_frame"] is not None
                            for name in HISTORICAL_POSITIVES))

    def test_owner_invalid_post_print_frames_reset_confirmation(self):
        manifest, expected = self.read_metadata()
        sequences = {s["id"]: s for s in manifest["sequences"]}
        results = {s["id"]: s for s in expected["sequences"]}
        rise = sequences["clear-cryogrip-post-print-rise"]
        self.assertEqual(len(rise["frames"]), 30)
        self.assertEqual([f["inspection_eligible"] for f in rise["frames"]],
                         [True] * 18 + [False] * 12)
        self.assertEqual([f["evaluation_scope"] for f in rise["frames"]],
                         ["retention_rehearsal"] * 14 + ["same_run_excluded_from_gradients"] * 4
                         + ["invalid_inspection_context"] * 12)
        scored = results[rise["id"]]
        self.assertIsNone(scored["alarm_on_frame"])
        self.assertTrue(all(not f["alarm_event"] for f in scored["frames"][18:]))
        self.assertEqual(rise["physical_plate_id"], "plate-02")
        self.assertIn("Owner confirmed", rise["physical_plate_label_provenance"])
        # Keep the original after-capture status, independently of owner's eligibility review.
        self.assertEqual([f["inspection_active_after_capture"] for f in rise["frames"]],
                         [True] * 29 + [False])

    def test_new_positive_pairs_have_explicit_scope_and_real_native_inputs(self):
        manifest, expected = self.read_metadata()
        sequences = {s["id"]: s for s in manifest["sequences"]}
        results = {s["id"]: s for s in expected["sequences"]}
        early = sequences["debris-pink-earliest-visible-rehearsal"]
        self.assertEqual([f["source_frame_number"] for f in early["frames"]], [31, 32])
        self.assertTrue(all(f["evaluation_scope"] == "retention_rehearsal" for f in early["frames"]))
        self.assertEqual(results[early["id"]]["alarm_on_frame"], early["frames"][1]["path"])
        for name in LIVE_CASES:
            sequence, scored = sequences[name], results[name]
            self.assertEqual(len(sequence["frames"]), 2)
            self.assertTrue(all(f["inspection_eligible"] and f["visible_obstruction"]
                                for f in sequence["frames"]))
            self.assertTrue(all(f["evaluation_scope"] == "live_validation_excluded_from_gradients"
                                for f in sequence["frames"]))
            self.assertEqual(scored["alarm_on_frame"], sequence["frames"][1]["path"])
            self.assertTrue(all("native_score" in f for f in scored["frames"]))
            self.assertTrue(all(any(m["kind"] == "deployed_runner_alarm_input"
                                    for m in f["native_reference"]["measurements"])
                                for f in scored["frames"]))
            self.assertEqual(sequence["physical_plate_id"], "plate-02")
        self.assertIn("remains unresolved", sequences["debris-intermittent-live"]["evaluation_role"])

    def test_known_clear_hard_pairs_remain_rehearsal_and_do_not_alarm(self):
        manifest, expected = self.read_metadata()
        sequences = {s["id"]: s for s in manifest["sequences"]}
        results = {s["id"]: s for s in expected["sequences"]}
        for name in ("clear-worn-original-rehearsal", "clear-cryogrip-bright-rehearsal",
                     "clear-pey-dim-rehearsal"):
            sequence = sequences[name]
            self.assertEqual(len(sequence["frames"]), 2)
            a, b = sequence["frames"]
            self.assertEqual(b["source_frame_number"], a["source_frame_number"] + 1)
            self.assertTrue(all(not f["visible_obstruction"] and f["inspection_eligible"]
                                and f["evaluation_scope"] == "retention_rehearsal"
                                for f in sequence["frames"]))
            self.assertIsNone(results[name]["alarm_on_frame"])
            self.assertTrue(all(not f["above_threshold"] for f in results[name]["frames"]))
        for name, sequence in sequences.items():
            if name.startswith("clear-"):
                self.assertIsNone(results[name]["alarm_on_frame"])


if __name__ == "__main__":
    unittest.main()
