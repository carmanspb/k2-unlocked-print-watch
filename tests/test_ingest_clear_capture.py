import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from training.bed_debris.ingest_clear_capture import ingest
from training.bed_debris.archive_utils import read_jsonl


class IngestClearCaptureTest(unittest.TestCase):
    def test_excludes_only_frames_without_visible_detail(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "source"
            source.mkdir()
            for name in ("images.jsonl", "runs.jsonl", "labels.jsonl",
                         "alarm-smoke-test.jsonl"):
                (source / name).write_text("")
            (source / "physical-plate-map.json").write_text(json.dumps({"empty": {}, "debris": {}}))
            (source / "split-map.json").write_text("{}")
            image_root = root / "images"
            capture = image_root / "batch/plate-01/clear-repeat-01"
            capture.mkdir(parents=True)
            (capture / "capture.json").write_text(json.dumps({
                "condition": "clear", "physical_plate_id": "plate-01"}))
            detailed = Image.new("L", (16, 16))
            detailed.putdata([0 if (x + y) % 2 else 255
                              for y in range(16) for x in range(16)])
            detailed.save(capture / "up-upper-0000.jpg")
            detailed.save(capture / "down-upper-0000.jpg")
            small_visible_area = Image.new("L", (16, 16), 19)
            for y in range(4):
                for x in range(4):
                    small_visible_area.putpixel((x, y), 180)
            small_visible_area.save(capture / "down-lower-0000.jpg")
            rows = []
            for sweep in ("up-upper", "down-upper", "down-lower"):
                name = f"{sweep}-0000.jpg"
                rows.append({"file": name, "physical_plate_id": "plate-01",
                             "condition": "clear", "sweep": sweep,
                             "lighting": "on" if sweep == "up-upper" else "off",
                             "captured_utc": "2026-12-13T00:00:00+00:00",
                             "bytes": (capture / name).stat().st_size})
            (capture / "manifest.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
            output = root / "output"
            ingest(source, capture, image_root, "train", output)
            indexed = read_jsonl(output / "images.jsonl")
            self.assertEqual([x["usable"] for x in indexed], [True, False, False])
            self.assertEqual(indexed[1]["exclusion_reason"], "light_off")
            self.assertGreater(indexed[2]["std_gray"], 5)
            self.assertLess(indexed[2]["mean_gray"], 35)
            self.assertEqual(indexed[2]["exclusion_reason"], "light_off")
            self.assertEqual(len(read_jsonl(output / "labels.jsonl")), 1)
            self.assertEqual(read_jsonl(output / "runs.jsonl")[0]["usable_frames"], 1)


if __name__ == "__main__":
    unittest.main()
