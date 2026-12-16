import unittest

from training.bed_debris.evaluate_test_dataset import summarize


class TestSweepSummary(unittest.TestCase):
    def test_pair_crossing_first_appearance_is_not_object_confirmation(self):
        frames = [f'frame-{index:04d}.jpg' for index in range(1, 6)]
        scores = [0.1, 0.9, 0.9, 0.1, 0.9]
        result = summarize(frames, scores, [None] * 5, frames[2], frames[3], 0.75)
        self.assertEqual(result['first_pair'], [frames[1], frames[2]])
        self.assertEqual(result['pre_appearance_pairs'], 1)
        self.assertIsNone(result['first_pair_after_appearance'])

    def test_clear_run_counts_any_consecutive_pair_as_false_alarm(self):
        frames = [f'frame-{index:04d}.jpg' for index in range(1, 5)]
        result = summarize(frames, [0.8, 0.2, 0.9, 0.9], [None] * 4,
                           None, None, 0.75)
        self.assertTrue(result['clear_false_alarm'])
        self.assertEqual(result['first_pair'], frames[2:4])

    def test_delay_uses_confirming_frame_and_capture_times(self):
        frames = [f'frame-{index:04d}.jpg' for index in range(1, 5)]
        stamps = ['2026-12-15T00:00:00+00:00', '2026-12-15T00:00:01+00:00',
                  '2026-12-15T00:00:02+00:00', '2026-12-15T00:00:03+00:00']
        result = summarize(frames, [0.1, 0.2, 0.8, 0.9], stamps,
                           frames[1], frames[2], 0.75)
        self.assertEqual(result['first_pair_after_appearance'], frames[2:4])
        self.assertEqual(result['frames_after_first_appearance'], 2)
        self.assertEqual(result['delay_from_first_appearance_seconds'], 2.0)
        self.assertEqual(result['delay_from_reliable_appearance_seconds'], 1.0)


if __name__ == '__main__':
    unittest.main()
