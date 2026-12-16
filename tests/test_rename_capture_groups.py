import json
import tempfile
import unittest
from pathlib import Path

from training.bed_debris.rename_capture_groups import rename_groups
from training.bed_debris.stage_hf_dataset import digest, stage, verify


class RenameCaptureGroupsTests(unittest.TestCase):
    def test_renaming_keeps_labels_and_image_checksums_aligned(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source"
            relative = "original/empty-2026-01-01/plate-01/frame.jpg"
            image = source / "images" / relative
            image.parent.mkdir(parents=True)
            image.write_bytes(b"image")
            (source / "labels.jsonl").write_text(json.dumps({
                "image": relative, "source_image": "empty-2026-01-01/plate-01/frame.jpg",
                "split": "train", "label": 0, "recipe": "original"}) + "\n")
            (source / "provenance.jsonl").write_text(json.dumps({
                "image": relative, "source_image": "empty-2026-01-01/plate-01/frame.jpg",
                "sha256": digest(image)}) + "\n")
            output = root / "output"
            stage(source, output)
            rename_groups(output, {"empty-2026-01-01": "empty-primary"})
            self.assertEqual(verify(output)["label_count"], 1)
            row = json.loads((output / "labels.jsonl").read_text())
            self.assertEqual(row["image"], "original/empty-primary/plate-01/frame.jpg")
            self.assertEqual(row["source_image"], "empty-primary/plate-01/frame.jpg")


if __name__ == "__main__":
    unittest.main()
