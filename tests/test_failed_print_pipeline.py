import json
import importlib.util
import tempfile
import unittest
from pathlib import Path
from PIL import Image
from training.failed_print import pipeline
from training.failed_print.make_visible_failure_manifest import derive


class FailedPrintPipelineTests(unittest.TestCase):
    def test_visible_failure_requires_reviewed_evidence(self):
        def row(spaghetti, detachment):
            return {"labels": {"spaghetti": spaghetti, "detachment": detachment}}

        self.assertEqual(derive(row(1, None)), 1)
        self.assertEqual(derive(row(None, 1)), 1)
        self.assertEqual(derive(row(0, 0)), 0)
        self.assertIsNone(derive(row(0, None)))

    @unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("timm"),
                         "model dependencies unavailable")
    def test_logsumexp_head_preserves_local_failure_signal(self):
        import math
        import torch

        model = pipeline.make_model(("spaghetti",), pretrained=False, pooling="logsumexp")

        class FixedFeatures(torch.nn.Module):
            def forward(self, image):
                features = torch.zeros(image.shape[0], 1280, 2, 2)
                features[:, 0, 0, 0] = 4
                return features

        model.backbone = FixedFeatures()
        with torch.no_grad():
            model.classifier.weight.zero_()
            model.classifier.bias.zero_()
            model.classifier.weight[0, 0] = 1
        result = model(torch.zeros(1, 3, 360, 640)).item()
        expected = math.log((math.exp(8) + 3) / 4) / 2
        self.assertAlmostEqual(result, expected, places=5)
        self.assertGreater(result, 1)  # Mean pooling gives exactly 1.

    def row(self, root, name, contributor, printer, sequence, split=None):
        path = root / f"{name}.jpg"
        Image.new("RGB", (1280, 720), (len(name) * 10, 20, 30)).save(path)
        return {"image": str(path), "source": "fixture", "contributor": contributor,
                "printer": printer, "camera": printer + "-cam", "sequence": sequence, "split": split,
                "labels": {c: None for c in pipeline.CLASSES}, "license_ok": True}

    def test_split_keeps_shared_printer_and_contributor_together(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            rows = [self.row(root, "a", "owner-a", "printer-1", "one"),
                    self.row(root, "b", "owner-b", "printer-1", "two"),
                    self.row(root, "c", "owner-b", "printer-2", "three"),
                    self.row(root, "d", "owner-c", "printer-3", "four")]
            result = pipeline.assign_splits(rows)
            self.assertEqual(len({r["split"] for r in result[:3]}), 1)

    def test_split_validation_rejects_shared_contributor(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            rows = [self.row(root, "a", "same-owner", "printer-a", "one", "train"),
                    self.row(root, "b", "same-owner", "printer-b", "two", "val")]
            with self.assertRaises(ValueError): pipeline.validate_splits(rows)

    def test_camera_identity_is_kept_in_one_split(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            rows = [self.row(root, "a", "owner-a", "printer-a", "one"),
                    self.row(root, "b", "owner-b", "printer-b", "two")]
            rows[1]["camera"] = rows[0]["camera"]
            result = pipeline.assign_splits(rows)
            self.assertEqual(result[0]["split"], result[1]["split"])

    def test_nozzle_source_is_rejected_for_chamber_model(self):
        with self.assertRaisesRegex(ValueError, "outside the chamber-camera task"):
            pipeline.ensure_chamber_sources([{"source": "skz_nozzle"}])
        pipeline.ensure_chamber_sources([{"source": "skz_platform"}, {"source": "bambu"}])

    def test_ranking_metrics_reward_separation(self):
        rows = [{"labels": {"spaghetti": label}, "probabilities": {"spaghetti": score}}
                for label, score in [(1, 0.9), (1, 0.8), (0, 0.2), (0, 0.1)]]
        result = pipeline.ranking_metrics(rows, "spaghetti")
        self.assertEqual(result["auroc"], 1.0)
        self.assertEqual(result["average_precision"], 1.0)

    def test_ranking_metrics_tied_scores_ignore_input_order(self):
        rows = [{"labels": {"spaghetti": label}, "probabilities": {"spaghetti": 0.5}}
                for label in (1, 1, 0, 0)]
        for ordered in (rows, list(reversed(rows))):
            result = pipeline.ranking_metrics(ordered, "spaghetti")
            self.assertEqual(result["auroc"], 0.5)
            self.assertEqual(result["average_precision"], 0.5)

    def test_unknown_labels_required_and_not_assumed_negative(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            row = self.row(root, "a", "owner", "printer", "one")
            path = root / "rows.jsonl"
            del row["labels"]["visible_failure"]
            path.write_text(json.dumps(row) + "\n")
            self.assertIsNone(pipeline.read_rows(path)[0]["labels"]["spaghetti"])
            self.assertIsNone(pipeline.read_rows(path)[0]["labels"]["visible_failure"])
            del row["labels"]["stringing"]
            path.write_text(json.dumps(row) + "\n")
            with self.assertRaises(ValueError): pipeline.read_rows(path)

    def test_conflicting_preset_splits_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            rows = [self.row(root, "a", "owner", "printer", "one", "train"),
                    self.row(root, "b", "owner", "printer", "two", "test")]
            with self.assertRaises(ValueError): pipeline.assign_splits(rows)

    def test_sequence_rule_skips_untimed_frames(self):
        import argparse
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            predictions = root / "predictions.jsonl"
            rows = [{"printer": "p", "contributor": "o", "sequence": "s", "timestamp_s": None,
                     "onset_s": None, "labels": {"spaghetti": 0},
                     "probabilities": {"spaghetti": 0.99}} for _ in range(3)]
            predictions.write_text("".join(json.dumps(r) + "\n" for r in rows))
            report = root / "report.json"
            pipeline.evaluate(argparse.Namespace(predictions=str(predictions), output=str(report),
                                                  threshold=0.5, consecutive=3))
            result = json.loads(report.read_text())
            self.assertEqual(result["sequence_rule"]["skipped_untimed_prints"], 1)
            self.assertIsNone(result["sequence_rule"]["false_alarms_per_print"])

    def test_sequence_rule_excludes_unknown_truth_from_false_alarm_rate(self):
        import argparse
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            predictions = root / "predictions.jsonl"
            rows = []
            for sequence, label in (("normal", 0), ("unknown", None)):
                for i in range(3):
                    rows.append({"printer": sequence, "contributor": sequence, "sequence": sequence,
                                 "timestamp_s": i, "onset_s": None,
                                 "labels": {"spaghetti": label},
                                 "probabilities": {"spaghetti": 0.9}})
            predictions.write_text("".join(json.dumps(r) + "\n" for r in rows))
            report = root / "report.json"
            pipeline.evaluate(argparse.Namespace(predictions=str(predictions), output=str(report),
                                                  threshold=0.5, consecutive=3))
            result = json.loads(report.read_text())
            self.assertEqual(result["sequence_rule"]["evaluable_prints"], 1)
            self.assertEqual(result["sequence_rule"]["false_alarms_per_print"], 1.0)

    def test_audit_finds_exact_duplicate(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            rows = [self.row(root, "a", "owner-a", "printer-a", "one"),
                    self.row(root, "b", "owner-b", "printer-b", "two")]
            Path(rows[1]["image"]).write_bytes(Path(rows[0]["image"]).read_bytes())
            self.assertEqual(len(pipeline.audit(rows)["exact_duplicates"]), 1)


if __name__ == "__main__": unittest.main()
