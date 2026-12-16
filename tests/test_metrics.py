import unittest

from training.bed_debris.metrics import (
    confusion, require_plate_controls, score_run,
)


class MetricsTest(unittest.TestCase):
    def test_alarm_counts_include_miss_and_false_alarm(self):
        result = confusion([0.9, 0.1, 0.3, 0.8], [1, 1, 0, 0])
        self.assertEqual((result["tp"], result["fn"], result["tn"], result["fp"]),
                         (1, 1, 1, 1))
        self.assertEqual(result["balanced_accuracy"], 0.5)

    def test_rejects_mismatched_inputs(self):
        with self.assertRaises(ValueError):
            confusion([0.4], [])

    def test_positive_training_plate_requires_clear_control(self):
        labels = [{"split": "train", "physical_plate_id": "plate-03", "label": 1}]
        with self.assertRaises(ValueError):
            require_plate_controls(labels)
        labels.append({"split": "train", "physical_plate_id": "plate-03", "label": 0})
        require_plate_controls(labels)

    def test_alarm_after_safe_window_does_not_count_as_detection(self):
        run = {"run": "tall", "plate": "capture-06", "physical_plate_id": "plate-01",
               "expected_alarm_during_sweep": True}
        frames = [
            {"image": f"frame-{i}.jpg", "score": score,
             "captured_utc": f"2026-12-13T00:00:0{i}+00:00"}
            for i, score in enumerate((0.8, 0.1, 0.1, 0.9))
        ]
        result = score_run(run, frames, 0.5, {
            "first_visible_image": "frame-1.jpg",
            "last_safe_image": "frame-2.jpg",
        })
        self.assertTrue(result["any_alarm_correct"])
        self.assertFalse(result["timely_correct"])
        self.assertEqual(result["pre_visible_alarm_count"], 1)

    def test_clear_sweep_fails_on_one_alarm(self):
        run = {"run": "clear", "plate": "capture-01", "physical_plate_id": "plate-01",
               "expected_alarm_during_sweep": False}
        frames = [{"image": "frame-0.jpg", "score": 0.8,
                   "captured_utc": "2026-12-13T00:00:00+00:00"}]
        result = score_run(run, frames, 0.5)
        self.assertFalse(result["timely_correct"])
        self.assertTrue(result["confirmed_timely_correct"])
        self.assertFalse(result["confirmed_alarm_seen"])
        self.assertEqual(result["false_alarm_frames"], 1)

    def test_confirmation_requires_adjacent_alarms_and_reports_second_frame(self):
        run = {"run": "object", "plate": "plate-05", "physical_plate_id": "plate-05",
               "expected_alarm_during_sweep": True}
        frames = [
            {"image": f"frame-{i}.jpg", "score": score,
             "captured_utc": f"2026-12-13T00:00:0{i}+00:00"}
            for i, score in enumerate((0.9, 0.9, 0.1, 0.9, 0.1, 0.9, 0.9))
        ]
        result = score_run(run, frames, 0.8, {"first_visible_image": "frame-3.jpg"})
        self.assertEqual(result["pre_visible_confirmation_count"], 1)
        self.assertEqual(result["first_confirmed_image"], "frame-1.jpg")
        self.assertEqual(result["first_confirmed_alarm_after_visible_image"], "frame-6.jpg")
        self.assertEqual(result["first_confirmed_alarm_after_visible_s"], 3.0)

    def test_light_off_descent_is_excluded_from_assessment(self):
        run = {"run": "clear", "plate": "plate-01", "physical_plate_id": "plate-01",
               "expected_alarm_during_sweep": False}
        frames = [
            {"image": "up.jpg", "score": 0.1, "sweep": "up-upper",
             "captured_utc": "2026-12-13T00:00:00+00:00"},
            {"image": "down.jpg", "score": 0.9, "sweep": "down-upper",
             "captured_utc": "2026-12-13T00:00:01+00:00"},
            {"image": "down-lower.jpg", "score": 0.1, "sweep": "down-lower",
             "captured_utc": "2026-12-13T00:00:02+00:00"},
        ]
        result = score_run(run, frames, 0.5)
        self.assertTrue(result["timely_correct"])
        self.assertEqual(result["runtime_false_alarm_frames"], 0)
        self.assertEqual(result["frames_scored"], 1)
        self.assertFalse(result["any_alarm_seen"])

    def test_first_visible_without_safety_boundary_reports_delay_only(self):
        run = {"run": "object", "plate": "capture-06", "physical_plate_id": "plate-01",
               "expected_alarm_during_sweep": True}
        frames = [
            {"image": f"frame-{i}.jpg", "score": score,
             "captured_utc": f"2026-12-13T00:00:0{i}+00:00"}
            for i, score in enumerate((0.1, 0.1, 0.9))
        ]
        result = score_run(run, frames, 0.5, {"first_visible_image": "frame-1.jpg"})
        self.assertTrue(result["alarm_after_visible_seen"])
        self.assertEqual(result["first_alarm_after_visible_s"], 1.0)
        self.assertIsNone(result["timely_correct"])

    def test_ascent_alarm_excludes_late_descent_alarm(self):
        run = {"run": "object", "plate": "plate-01", "physical_plate_id": "plate-01",
               "expected_alarm_during_sweep": True}
        frames = [
            {"image": f"frame-{i}.jpg", "score": score, "sweep": sweep,
             "captured_utc": f"2026-12-13T00:00:0{i}+00:00"}
            for i, (score, sweep) in enumerate(((0.1, "up-lower"),
                                                (0.2, "up-upper"),
                                                (0.9, "down-upper")))
        ]
        result = score_run(run, frames, 0.5,
                           {"first_visible_image": "frame-0.jpg"})
        self.assertFalse(result["any_alarm_correct"])
        self.assertFalse(result["ascent_alarm_after_visible_seen"])
        self.assertIsNone(result["timely_correct"])


if __name__ == "__main__":
    unittest.main()
