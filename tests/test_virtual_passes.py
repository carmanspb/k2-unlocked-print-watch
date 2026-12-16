import unittest

from training.bed_debris.virtual_passes import build_virtual_passes


class VirtualPassesTest(unittest.TestCase):
    def test_keeps_only_light_on_rising_frames(self):
        rows = []
        for i, (sweep, light) in enumerate((
            ("up-lower", "on"), ("up-upper", "on"),
            ("down-upper", "off"), ("down-lower", "off"),
        )):
            rows.append({"kind": "empty", "plate": "plate-04", "run": "repeat-01",
                         "physical_plate_id": "plate-04", "split": "train",
                         "usable": True, "sweep": sweep, "lighting": light,
                         "captured_utc": f"2026-12-13T00:00:0{i}+00:00",
                         "image": f"frame-{i}.jpg"})
        virtual = build_virtual_passes(rows)
        self.assertEqual([row["image"] for row in virtual],
                         ["frame-0.jpg", "frame-1.jpg"])
        self.assertEqual([row["bottom_to_top_index"] for row in virtual], [0, 1])
        self.assertEqual({row["split"] for row in virtual}, {"train"})
        self.assertEqual({row["virtual_pass"] for row in virtual},
                         {"repeat-01/up-light-on"})


if __name__ == "__main__":
    unittest.main()
