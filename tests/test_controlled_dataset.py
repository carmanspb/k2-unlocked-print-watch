"""Guard the review dataset against cross-run leakage and changed validation."""

import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from training.bed_debris.prepare_controlled_dataset import build, transform, warp


def jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


class ControlledDatasetTests(unittest.TestCase):
    def test_sensor_noise_is_saved_from_a_repeatable_seed(self):
        image = Image.new("RGB", (24, 16), (120, 120, 120))
        recipe = {"brightness": 1, "contrast": 1, "saturation": 1,
                  "hue_degrees": 0, "noise_sigma": 5}
        first = transform(image, recipe, seed=42).tobytes()
        self.assertEqual(first, transform(image, recipe, seed=42).tobytes())
        self.assertNotEqual(first, transform(image, recipe, seed=43).tobytes())

    def test_warp_preserves_border_objects_and_is_deterministic(self):
        image = Image.new("RGB", (24, 16), "black")
        image.putpixel((0, 8), (255, 255, 0))
        image.putpixel((12, 8), (255, 0, 0))
        first = warp(image, 3.0, -2.0)
        self.assertEqual(first.getpixel((0, 8)), (255, 255, 0))
        self.assertEqual(first.tobytes(), warp(image, 3.0, -2.0).tobytes())
        self.assertNotEqual(first.tobytes(), image.tobytes())

    def test_visibility_override_adds_earlier_frames_and_removes_false_start(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            base, source, output = (root / name for name in ("base", "source", "out"))
            base.mkdir()
            run_dir = source / "capture" / "run"
            run_dir.mkdir(parents=True)
            for name in ("up-lower-0000.jpg", "up-lower-0001.jpg", "up-lower-0002.jpg",
                         "up-upper-0000.jpg"):
                Image.new("RGB", (20, 10), (150, 60, 40)).save(run_dir / name)
            jsonl(base / "labels.jsonl", [{"image": "capture/run/up-lower-0000.jpg",
                                           "run": "run", "label": 0, "lighting": "on",
                                           "physical_plate_id": "plate-01", "split": "train"},
                                          {"image": "capture/run/up-lower-0001.jpg",
                                           "run": "run", "label": 1, "lighting": "on",
                                           "physical_plate_id": "plate-01", "split": "train"},
                                          {"image": "capture/run/up-upper-0000.jpg",
                                           "run": "run", "label": 1, "lighting": "on",
                                           "physical_plate_id": "plate-01", "split": "train"}])
            jsonl(base / "images.jsonl", [])
            visibility = root / "visibility.json"
            visibility.write_text("{}")
            plan = root / "plan.json"
            plan.write_text(json.dumps({"input_size": [16, 8], "promote_to_train": [],
                                        "promote_to_validation": [], "recipes": {},
                                        "first_appearance": {
                                            "run": "capture/run/up-lower-0000.jpg"},
                                        "first_reliable_positive": {
                                            "run": "capture/run/up-lower-0002.jpg"}}))
            build(base=base, source=source, visibility=visibility, plan=plan, output=output)
            rows = [json.loads(line) for line in (output / "labels.jsonl").read_text().splitlines()]
            self.assertEqual({r["source_image"].split("/")[-1] for r in rows},
                             {"up-lower-0002.jpg", "up-upper-0000.jpg"})

    def test_fixed_variants_only_on_training_and_same_for_both_labels(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            base, source, output = (root / name for name in ("base", "source", "out"))
            base.mkdir()
            source.mkdir()
            originals = [
                {"image": "clear/a.jpg", "run": "clear", "label": 0,
                 "physical_plate_id": "plate-01", "lighting": "on", "split": "train"},
                {"image": "obstruction/a.jpg", "run": "obstruction", "label": 1,
                 "physical_plate_id": "plate-01", "lighting": "on", "split": "train"},
                {"image": "validation/a.jpg", "run": "validation", "label": 1,
                 "physical_plate_id": "plate-04", "lighting": "on", "split": "validation"},
            ]
            jsonl(base / "labels.jsonl", originals)
            jsonl(base / "images.jsonl", [])
            for row in originals:
                path = source / row["image"]
                path.parent.mkdir(parents=True)
                Image.new("RGB", (20, 10), (150, 60, 40)).save(path)
            visibility = root / "visibility.json"
            visibility.write_text("{}")
            plan = root / "plan.json"
            plan.write_text(json.dumps({"input_size": [16, 8],
                                        "promote_to_train": [], "promote_to_validation": [],
                                        "recipes": {"dim": {"brightness": 0.7,
                                                             "contrast": 0.9,
                                                             "saturation": 0.5,
                                                             "hue_degrees": 10}}}))
            build(base=base, source=source, visibility=visibility, plan=plan, output=output)
            rows = [json.loads(line) for line in (output / "labels.jsonl").read_text().splitlines()]
            self.assertEqual({(r["label"], r["recipe"]) for r in rows if r["split"] == "train"},
                             {(0, "original"), (0, "dim"), (1, "original"), (1, "dim")})
            self.assertEqual([r["recipe"] for r in rows if r["split"] == "validation"],
                             ["original"])
            self.assertEqual(sum(r["review_status"] == "pending" for r in rows), 2)


if __name__ == "__main__":
    unittest.main()
