import tempfile
import unittest
from pathlib import Path
from PIL import Image
from training.failed_print.intake_yolo import convert


class YoloIntakeTests(unittest.TestCase):
    def test_empty_annotation_is_unknown(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            images = root / "images"; labels = root / "labels"
            images.mkdir(); labels.mkdir()
            Image.new("RGB", (640, 360)).save(images / "print-a-frame_0001.png")
            (labels / "print-a-frame_0001.txt").write_text("")
            row = convert(images, labels, "skz_platform", "SKZ", "unknown", "skz-cam", r"^(.*)-frame_\d+$", set())[0]
            self.assertTrue(all(v is None for v in row["labels"].values()))

    def test_box_positive_requires_explicit_acceptance(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            images = root / "images"; labels = root / "labels"
            images.mkdir(); labels.mkdir()
            Image.new("RGB", (640, 360)).save(images / "print-a-frame_0001.png")
            (labels / "print-a-frame_0001.txt").write_text("3 0.5 0.5 0.2 0.2\n")
            row = convert(images, labels, "skz_platform", "SKZ", "unknown", "skz-cam", r"^(.*)-frame_\d+$", set())[0]
            self.assertIsNone(row["labels"]["spaghetti"])
            row = convert(images, labels, "skz_platform", "SKZ", "unknown", "skz-cam", r"^(.*)-frame_\d+$", {"spaghetti"})[0]
            self.assertEqual(row["labels"]["spaghetti"], 1)
            self.assertIsNone(row["labels"]["stringing"])

if __name__ == "__main__": unittest.main()
