import unittest

from training.bed_debris.sampling import (blended_plate_weights, focused_frame_weights,
                                          targeted_run_weights)


class SamplingTest(unittest.TestCase):
    def test_strength_is_intermediate_and_preserves_positive_weights(self):
        rows = ([{"label": 0, "physical_plate_id": "01", "run": "clear"}] * 10 +
                [{"label": 1, "physical_plate_id": "01", "run": "object"}] * 2 +
                [{"label": 0, "physical_plate_id": "02", "run": "clear"}])
        ordinary = blended_plate_weights(rows, 0)
        middle = blended_plate_weights(rows, 0.5)
        balanced = blended_plate_weights(rows, 1)
        self.assertTrue(all(weight == 1 for weight in ordinary))
        self.assertAlmostEqual(sum(middle), len(rows))
        self.assertLess(middle[0], ordinary[0])
        self.assertGreater(middle[10], ordinary[10])
        self.assertLess(middle[10], balanced[10])

    def test_rejects_invalid_strength(self):
        with self.assertRaises(ValueError):
            blended_plate_weights([{"label": 0, "physical_plate_id": "01", "run": "x"}], 1.1)

    def test_focuses_early_positive_and_reflective_clear_without_changing_class_mix(self):
        rows = [
            {"label": 1, "physical_plate_id": "plate-05", "run": "object",
             "image": f"original/run/up-lower-{i:04}.jpg",
             "source_image": f"run/up-lower-{i:04}.jpg"}
            for i in (9, 10, 11, 12)
        ] + [
            {"label": 0, "physical_plate_id": plate, "run": "clear", "image": f"{plate}.jpg"}
            for plate in ("plate-01", "plate-04")
        ]
        weights = focused_frame_weights(rows, early_frames=2, early_boost=3,
                                        reflective_clear_boost=2,
                                        reflective_plates={"plate-04"})
        self.assertGreater(weights[0], weights[2])
        self.assertGreater(weights[5], weights[4])
        self.assertAlmostEqual(sum(weights[:4]), 4)
        self.assertAlmostEqual(sum(weights[4:]), 2)

    def test_targeted_sampling_emphasizes_dark_plate_early_frames_and_balances_classes(self):
        rows = [
            {"label": 1, "physical_plate_id": plate, "run": f"{plate}-object",
             "image": f"{plate}/up-lower-{frame:04}.jpg"}
            for plate in ("plate-02", "plate-05") for frame in range(4)
        ] + [
            {"label": 0, "physical_plate_id": plate, "run": f"{plate}-clear",
             "image": f"{plate}-clear.jpg"}
            for plate in ("plate-02", "plate-05")
        ]
        weights = targeted_run_weights(rows, target_plates={"plate-02"},
                                       run_boost=3, early_boost=4, early_frames=2)
        self.assertGreater(weights[0], weights[2])
        self.assertGreater(sum(weights[:4]), sum(weights[4:8]))
        self.assertGreater(weights[8], weights[9])
        self.assertAlmostEqual(sum(weights[:8]), 1)
        self.assertAlmostEqual(sum(weights[8:]), 1)

    def test_targeted_run_does_not_boost_every_run_on_the_same_plate(self):
        rows = [
            {"label": 1, "physical_plate_id": "plate-04", "run": run,
             "image": f"{run}/frame-{frame:04}.jpg"}
            for run in ("light-object", "dark-object") for frame in range(1, 5)
        ] + [
            {"label": 0, "physical_plate_id": "plate-04", "run": run,
             "image": f"{run}/clear.jpg"}
            for run in ("light-object", "dark-object")
        ]
        weights = targeted_run_weights(
            rows, target_plates=set(), target_runs={"plate-04/light-object"},
            run_boost=3, early_boost=4, early_frames=2,
        )
        self.assertGreater(weights[0], weights[2])
        self.assertGreater(sum(weights[:4]), sum(weights[4:8]))
        self.assertGreater(weights[8], weights[9])
        self.assertAlmostEqual(sum(weights[:8]), 1)
        self.assertAlmostEqual(sum(weights[8:]), 1)


if __name__ == "__main__":
    unittest.main()
