"""Export must preserve measured references as well as binary decisions."""
import unittest

try:
    from training.bed_debris.export_ncnn import check_reference
except ImportError:
    check_reference = None


@unittest.skipIf(check_reference is None, "Requires the export toolchain")
class ExportReferenceTests(unittest.TestCase):
    def setUp(self):
        self.frame = dict(path="images/clear/frame-0001.png", pytorch_logit=-2.0,
                          ncnn_logit=-2.0, pytorch_score=0.1192, ncnn_score=0.1192)
        self.tolerances = dict(recommended_abs_logit_tolerance=0.05,
                               recommended_abs_score_tolerance=0.01)

    def test_matching_references_pass(self):
        check_reference(self.frame, -2.0, -2.0, 0.1192, 0.1192, self.tolerances)

    def test_changed_scores_fail_even_below_alarm_threshold(self):
        with self.assertRaisesRegex(ValueError, "Stored pytorch_score reference differs"):
            check_reference(self.frame, -2.0, -2.0, 0.2, 0.2, self.tolerances)

    def test_changed_logits_fail_even_with_same_binary_decision(self):
        with self.assertRaisesRegex(ValueError, "Stored pytorch_logit reference differs"):
            check_reference(self.frame, -3.0, -3.0, 0.0474, 0.0474, self.tolerances)

    def test_nonfinite_reference_fails(self):
        self.frame["ncnn_logit"] = float("nan")
        with self.assertRaisesRegex(ValueError, "Stored ncnn_logit reference differs"):
            check_reference(self.frame, -2.0, -2.0, 0.1192, 0.1192, self.tolerances)
