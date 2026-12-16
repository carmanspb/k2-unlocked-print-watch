import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from training.bed_debris.archive_utils import read_jsonl
from training.bed_debris.ingest_obstructed_capture import ingest


class IngestObstructedCaptureTest(unittest.TestCase):
    def test_labels_visible_frames_and_excludes_dark_frame(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "source"
            source.mkdir()
            for name in ("images.jsonl", "runs.jsonl", "labels.jsonl",
                         "alarm-smoke-test.jsonl"):
                (source / name).write_text("")
            (source / "physical-plate-map.json").write_text(
                json.dumps({"empty": {}, "debris": {}}))
            (source / "split-map.json").write_text("{}")
            (source / "visibility-review.json").write_text("{}")
            image_root = root / "images"
            capture = image_root / "batch/plate-04/orange-blob"
            capture.mkdir(parents=True)
            (capture / "capture.json").write_text(json.dumps({
                "condition": "obstructed", "physical_plate_id": "plate-04"}))
            names = ("up-lower-0000.jpg", "up-lower-0001.jpg",
                     "up-upper-0000.jpg", "down-upper-0000.jpg")
            for name in names:
                image = Image.new("L", (16, 16))
                image.putdata([0 if (x + y) % 2 else 255
                               for y in range(16) for x in range(16)])
                image.save(capture / name)
            rows = []
            for name in names:
                rows.append({"file": name, "physical_plate_id": "plate-04",
                             "condition": "obstructed", "sweep": name.rsplit("-", 1)[0],
                             "lighting": "off" if name.startswith("down") else "on",
                             "captured_utc": "2026-12-14T00:00:00+00:00",
                             "bytes": (capture / name).stat().st_size})
            (capture / "manifest.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in rows))
            output = root / "output"
            ingest(source, capture, image_root, "train", output, "up-lower-0001.jpg")
            indexed = read_jsonl(output / "images.jsonl")
            labels = read_jsonl(output / "labels.jsonl")
            self.assertEqual([row["usable"] for row in indexed],
                             [True, True, True, False])
            self.assertEqual(indexed[-1]["exclusion_reason"], "light_off")
            self.assertEqual([Path(row["image"]).name for row in labels],
                             ["up-lower-0001.jpg", "up-upper-0000.jpg"])
            self.assertEqual({row["split"] for row in indexed}, {"train"})
            self.assertFalse(read_jsonl(output / "runs.jsonl")[0]["visibility_review_complete"])
            (capture / "capture.json").write_text(json.dumps({
                "condition": "obstructed", "physical_plate_id": "plate-04",
                "data_role": "acceptance_only"}))
            with self.assertRaisesRegex(ValueError, "Acceptance captures"):
                ingest(source, capture, image_root, "train", root / "reused",
                       "up-lower-0001.jpg")


if __name__ == "__main__":
    unittest.main()
