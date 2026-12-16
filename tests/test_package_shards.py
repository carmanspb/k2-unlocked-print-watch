import json
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

from training.bed_debris.archive_utils import safe_image_path
from training.bed_debris.package_shards import package
from training.bed_debris.unpack import unpack


def jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


class PackageShardsTest(unittest.TestCase):
    def test_rejects_path_escape(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(ValueError):
                safe_image_path(Path(temp), "../private.jpg")

    def test_archives_are_independent_capture_runs(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            images = root / "images"
            rows = []
            for split, kind, plate, run in (
                ("train", "empty", "plate-01", "plate-01"),
                ("train", "debris", "plate-05", "red-piece"),
                ("validation", "empty", "plate-03", "plate-03"),
                ("validation", "debris", "plate-05", "black-piece"),
                ("test", "empty", "plate-04", "plate-04"),
                ("test", "debris", "plate-06", "tall-object"),
            ):
                image = f"capture/{run}/frame.jpg"
                path = images / image
                path.parent.mkdir(parents=True)
                path.write_bytes(b"synthetic-frame")
                physical_plate = ("plate-01" if run == "red-piece" else
                                  "plate-03" if run == "black-piece" else
                                  "plate-04" if run == "tall-object" else plate)
                rows.append({"image": image, "split": split, "kind": kind,
                             "plate": plate, "physical_plate_id": physical_plate,
                             "run": run, "usable": True, "sweep": "up-upper",
                             "lighting": "on", "captured_utc": "2026-12-13T00:00:00+00:00"})
            labels, smoke, index, runs, rules, plate_map = (root / name for name in
                ("labels.jsonl", "smoke.jsonl", "index.jsonl", "runs.jsonl", "rules.json", "plate-map.json"))
            jsonl(labels, [{**row, "label": int(row["kind"] == "debris")}
                           for row in rows if row["split"] != "test"])
            jsonl(smoke, [rows[-1]])
            jsonl(index, rows)
            jsonl(runs, [])
            rules.write_text("{}")
            plate_map.write_text(json.dumps({
                "empty": {row["run"]: row["physical_plate_id"] for row in rows if row["kind"] == "empty"},
                "debris": {row["run"]: row["physical_plate_id"] for row in rows if row["kind"] == "debris"},
            }))
            result = package(labels, smoke, index, runs, rules, plate_map,
                             images, root / "out")
            self.assertEqual(result["image_count"], 6)
            self.assertEqual(len(result["archives"]), 6)
            for item in result["archives"]:
                with ZipFile(root / "out" / item["file"]) as archive:
                    self.assertEqual(len(archive.namelist()), 2)
                    self.assertIn("dataset/run-info/" + Path(item["file"]).stem + ".json",
                                  archive.namelist())
            with ZipFile(root / "out" / "bed-debris-metadata.zip") as archive:
                self.assertIn("dataset/labels.jsonl", archive.namelist())
                self.assertIn("dataset/curation-rules.json", archive.namelist())
                self.assertIn("dataset/physical-plate-map.json", archive.namelist())
                self.assertIn("dataset/virtual-passes.jsonl", archive.namelist())
                self.assertIn("dataset/shards.json", archive.namelist())
            self.assertEqual(unpack(root / "out", root / "unpacked"), 6)
            self.assertTrue((root / "unpacked/dataset/local-reports/capture/tall-object/frame.jpg").is_file())

    def test_repeat_clear_runs_get_distinct_archive_names(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            images = root / "images"
            rows = []
            for run in ("plate-01", "clear-repeat-01"):
                image = f"capture/{run}/frame.jpg"
                path = images / image
                path.parent.mkdir(parents=True)
                path.write_bytes(b"synthetic-frame")
                rows.append({"image": image, "split": "train", "kind": "empty",
                             "plate": "plate-01", "physical_plate_id": "plate-01",
                             "run": run, "usable": True, "label": 0,
                             "sweep": "up-upper", "lighting": "on",
                             "captured_utc": "2026-12-13T00:00:00+00:00"})
            files = {name: root / name for name in
                     ("labels.jsonl", "smoke.jsonl", "index.jsonl", "runs.jsonl",
                      "rules.json", "plate-map.json")}
            jsonl(files["labels.jsonl"], rows)
            jsonl(files["smoke.jsonl"], [])
            jsonl(files["index.jsonl"], rows)
            jsonl(files["runs.jsonl"], [])
            files["rules.json"].write_text("{}")
            files["plate-map.json"].write_text(json.dumps({
                "empty": {run: "plate-01" for run in ("plate-01", "clear-repeat-01")},
                "debris": {},
            }))
            result = package(files["labels.jsonl"], files["smoke.jsonl"],
                             files["index.jsonl"], files["runs.jsonl"],
                             files["rules.json"], files["plate-map.json"],
                             images, root / "out")
            self.assertEqual(len({item["file"] for item in result["archives"]}), 2)

    def test_usable_unlabeled_frame_stays_in_capture_archive(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            images = root / "images"
            rows = []
            for i in range(2):
                image = f"capture/plate-01/up-lower-{i:04d}.jpg"
                path = images / image
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"synthetic-frame")
                rows.append({"image": image, "split": "train", "kind": "empty",
                             "plate": "plate-01", "physical_plate_id": "plate-01",
                             "run": "plate-01", "usable": True, "sweep": "up-lower",
                             "lighting": "on",
                             "captured_utc": f"2026-12-13T00:00:0{i}+00:00"})
            files = {name: root / name for name in
                     ("labels.jsonl", "smoke.jsonl", "index.jsonl", "runs.jsonl",
                      "rules.json", "plate-map.json")}
            jsonl(files["labels.jsonl"], [{**rows[0], "label": 0}])
            jsonl(files["smoke.jsonl"], [])
            jsonl(files["index.jsonl"], rows)
            jsonl(files["runs.jsonl"], [])
            files["rules.json"].write_text("{}")
            files["plate-map.json"].write_text(json.dumps({
                "empty": {"plate-01": "plate-01"}, "debris": {},
            }))
            result = package(files["labels.jsonl"], files["smoke.jsonl"],
                             files["index.jsonl"], files["runs.jsonl"],
                             files["rules.json"], files["plate-map.json"],
                             images, root / "out")
            self.assertEqual(result["image_count"], 2)
            self.assertEqual(result["archives"][0]["images"], 2)


if __name__ == "__main__":
    unittest.main()
