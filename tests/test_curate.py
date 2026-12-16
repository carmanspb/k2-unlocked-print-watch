import unittest

from training.bed_debris.curate import alarm_label, curate


RULES = {
    "train": {"red-piece-front-right-light-pair-11": {"up-upper": 0}},
    "validation": {"black-piece-center-light-pair-12": {"up-upper": 0}},
}


def row(*, run="red-piece-front-right-light-pair-11", split="train",
        sweep="up-upper", frame=0, kind="debris", source_label="debris_candidate",
        usable=True, human_present=False):
    return {
        "image": f"debris/{run}/{sweep}-{frame:04d}.jpg",
        "run": run, "split": split, "sweep": sweep, "kind": kind,
        "source_label": source_label, "usable": usable,
        "human_present": human_present, "lighting": "on",
        "physical_plate_id": "plate-03",
    }


class CurateTest(unittest.TestCase):
    def test_keeps_only_reviewed_positive_frames(self):
        self.assertEqual(alarm_label(row(), RULES), 1)
        self.assertIsNone(alarm_label(row(sweep="up-lower"), RULES))
        self.assertIsNone(alarm_label(row(run="unknown-run"), RULES))
        self.assertIsNone(alarm_label(row(usable=False), RULES))
        self.assertIsNone(alarm_label(row(human_present=True), RULES))

    def test_validation_uses_explicit_visibility(self):
        visible = row(run="blob-front-right-03-full", split="validation",
                      source_label="debris_visible")
        hidden = row(run="blob-front-right-03-full", split="validation",
                     source_label="object_out_of_frame")
        self.assertEqual(alarm_label(visible, RULES), 1)
        self.assertIsNone(alarm_label(hidden, RULES))

    def test_clear_capture_frames_are_negative_in_both_lighting_passes(self):
        self.assertEqual(alarm_label(row(kind="empty"), RULES), 0)
        self.assertEqual(alarm_label(row(kind="empty", sweep="up-lower"), RULES), 0)
        self.assertEqual(alarm_label(row(kind="empty", sweep="down-lower"), RULES), 0)
        self.assertIsNone(alarm_label(row(kind="empty", sweep="down-lower", usable=False), RULES))

    def test_curate_requires_both_labels_in_each_split(self):
        rows = [row(), row(kind="empty"),
                row(run="black-piece-center-light-pair-12", split="validation"),
                row(run="empty-plate", split="validation", kind="empty")]
        self.assertEqual(len(curate(rows, RULES)), 4)
        with self.assertRaises(ValueError):
            curate(rows[:2], RULES)


if __name__ == "__main__":
    unittest.main()
