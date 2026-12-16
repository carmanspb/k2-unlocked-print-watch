import json
import tempfile
import unittest
from pathlib import Path

from training.bed_debris.stage_hf_dataset import digest, stage, verify


class StageHfDatasetTests(unittest.TestCase):
    def test_test_split_is_counted_and_requires_test_path(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source"
            image = source / "images/original/test/plate-01/run/frame-0001.jpg"
            image.parent.mkdir(parents=True)
            image.write_bytes(b"example image")
            row = {"image": image.relative_to(source / "images").as_posix(),
                   "source_image": "test/plate-01/run/frame-0001.jpg",
                   "label": 0, "split": "test", "physical_plate_id": "plate-01"}
            (source / "labels.jsonl").write_text(json.dumps(row) + "\n")
            (source / "provenance.jsonl").write_text(
                json.dumps({"image": row["image"], "sha256": digest(image)}) + "\n")
            output = root / "staged"
            self.assertEqual(stage(source, output)["test_count"], 1)
            self.assertEqual(verify(output)["test_count"], 1)
            manifest = json.loads((output / "manifest.json").read_text())
            manifest["test_count"] = 0
            (output / "manifest.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "Test count differs"):
                verify(output)

    def test_stage_preserves_labeled_image_and_detects_change(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source"
            image = source / "images/original/capture/plate-01/run/frame.jpg"
            image.parent.mkdir(parents=True)
            image.write_bytes(b"example image")
            row = {"image": "original/capture/plate-01/run/frame.jpg", "label": 1,
                   "split": "train", "physical_plate_id": "plate-01"}
            (source / "labels.jsonl").write_text(json.dumps(row) + "\n")
            (source / "provenance.jsonl").write_text(
                json.dumps({"image": row["image"], "sha256": digest(image)}) + "\n")
            output = root / "staged"
            self.assertEqual(stage(source, output)["label_count"], 1)
            self.assertEqual(verify(output)["train_count"], 1)
            (output / "images" / row["image"]).write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Image checksum mismatch"):
                verify(output)


if __name__ == "__main__":
    unittest.main()
