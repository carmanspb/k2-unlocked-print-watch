"""Check that a local material bundle contains every labeled image."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

from training.bed_debris.package_controlled_material import package


class PackageControlledMaterialTests(unittest.TestCase):
    def test_run_archives_and_weights_are_reproducible_inputs(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            dataset = root / "dataset"
            image = dataset / "images" / "original" / "capture" / "a.jpg"
            image.parent.mkdir(parents=True)
            image.write_bytes(b"image")
            row = {"image": "original/capture/a.jpg", "source_image": "capture/a.jpg",
                   "split": "train", "physical_plate_id": "plate-01", "run": "capture",
                   "label": 1, "recipe": "original"}
            (dataset / "labels.jsonl").write_text(json.dumps(row) + "\n")
            (dataset / "provenance.jsonl").write_text(json.dumps({
                **row, "sha256": hashlib.sha256(b"image").hexdigest()}) + "\n")
            (dataset / "summary.json").write_text('{"status":"pending_visual_review"}')
            plan = root / "plan.json"
            plan.write_text("{}")
            weight = root / "model.pt"
            weight.write_bytes(b"weights")
            provenance = root / "model-provenance.json"
            provenance.write_text(json.dumps({"redistribution_review": "pending",
                                              "baseline.pt": {"sha256": hashlib.sha256(
                                                  b"weights").hexdigest()}}))
            config = root / "training-config.json"
            config.write_text('{"epochs": 12}')
            output = root / "bundle"
            result = package(dataset, plan, {"baseline.pt": weight}, output, provenance,
                             {"trained.pt": weight}, config)
            self.assertEqual(result["dataset_images"], 1)
            self.assertEqual(result["run_archives"], 1)
            with ZipFile(output / "bed-debris-train-plate-01-capture.zip") as archive:
                self.assertEqual(archive.read("images/original/capture/a.jpg"), b"image")
            with ZipFile(output / "input-weights.zip") as archive:
                self.assertEqual(archive.read("weights/baseline.pt"), b"weights")
            with ZipFile(output / "trained-weights.zip") as archive:
                self.assertEqual(archive.read("weights/trained.pt"), b"weights")
            with ZipFile(output / "dataset-metadata.zip") as archive:
                self.assertIn("model-provenance.json", archive.namelist())
                self.assertIn("trained-weights.json", archive.namelist())
                self.assertEqual(archive.read("training-config.json"), b'{"epochs": 12}')


if __name__ == "__main__":
    unittest.main()
