import json
import tempfile
import unittest
from pathlib import Path

from training.bed_debris.number_sweep_frames import number_sweeps
from training.bed_debris.stage_hf_dataset import digest, stage, verify


class NumberSweepFramesTests(unittest.TestCase):
    def test_lower_then_upper_and_first_positive(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source"
            rows, provenance = [], []
            for name, label in (("up-upper-0000.jpg", 1),
                                ("up-lower-0001.jpg", 1),
                                ("up-lower-0000.jpg", 0)):
                relative = f"original/capture/plate-01/run/{name}"
                image = source / "images" / relative
                image.parent.mkdir(parents=True, exist_ok=True)
                image.write_bytes(name.encode())
                rows.append({"image": relative, "source_image": f"capture/plate-01/run/{name}",
                             "label": label, "split": "train", "recipe": "original",
                             "run": "run", "physical_plate_id": "plate-01",
                             "physical_plate_name": "Test plate"})
                provenance.append({**rows[-1], "sha256": digest(image)})
            for filename, content in (("labels.jsonl", rows), ("provenance.jsonl", provenance)):
                (source / filename).write_text("".join(json.dumps(row) + "\n" for row in content))
            output = root / "dataset"
            stage(source, output)
            number_sweeps(output, root / "mapping.jsonl")
            self.assertEqual(verify(output)["label_count"], 3)
            breakdown = json.loads((output / "images/original/capture/plate-01/run/breakdown.json").read_text())
            self.assertEqual([frame["frame"] for frame in breakdown["frames"]],
                             ["frame-0001.jpg", "frame-0002.jpg", "frame-0003.jpg"])
            self.assertEqual(breakdown["first_appearance"], "frame-0002.jpg")
            self.assertEqual((output / "images/original/capture/plate-01/run/frame-0001.jpg").read_bytes(),
                             b"up-lower-0000.jpg")


if __name__ == "__main__":
    unittest.main()
