"""Export must preserve measured references as well as binary decisions."""
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch
from zipfile import ZipFile

from PIL import Image

try:
    from training.bed_debris import export_ncnn as exporter
    from training.bed_debris.export_ncnn import check_reference
except ImportError:
    exporter = None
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


@unittest.skipIf(exporter is None, "Requires the export toolchain")
class InspectionEligibilityTests(unittest.TestCase):
    def check_stream(self, eligibility, alarm_on, *, changed_reference=None):
        score = exporter.torch.tensor(2.0).sigmoid().item()
        frames = []
        for index, eligible in enumerate(eligibility, 1):
            frame = dict(path=f"images/frame-{index:04d}.png", pytorch_logit=2.0,
                         ncnn_logit=2.0, pytorch_score=score, ncnn_score=score,
                         above_threshold=True)
            if eligible is not None:
                frame["inspection_eligible"] = eligible
            frames.append(frame)
        if changed_reference is not None:
            frames[changed_reference]["pytorch_logit"] = -2.0
        expected = dict(threshold=0.75, consecutive_frames=2,
                        recommended_abs_logit_tolerance=0.05,
                        recommended_abs_score_tolerance=0.01,
                        sequences=[dict(id="constant-high", frames=frames,
                                        alarm_on_frame=alarm_on)])
        image = io.BytesIO()
        Image.new("RGB", (2, 2)).save(image, format="PNG")
        net = MagicMock()
        net.load_param.return_value = net.load_model.return_value = 0
        extractor = net.create_extractor.return_value.__enter__.return_value
        extractor.input.return_value = 0
        extractor.extract.return_value = (0, exporter.torch.tensor([2.0]))
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            fixtures = folder / "fixtures.zip"
            with ZipFile(fixtures, "w") as archive:
                archive.writestr("expected-results.json", json.dumps(expected))
                for frame in frames:
                    archive.writestr(frame["path"], image.getvalue())
            with patch.object(exporter.ncnn, "Net", return_value=net):
                return exporter.check_parity(
                    lambda tensor: exporter.torch.tensor([2.0]), folder,
                    fixtures, 2, 2,
                    dict(recommended_threshold=0.75, confirmation_frames=2))

    def test_ineligible_high_resets_confirmation(self):
        result = self.check_stream([True, False, True], None)
        self.assertEqual(result["frames"], 3)

    def test_two_eligible_highs_after_reset_confirm(self):
        self.check_stream([True, False, True, True], "images/frame-0004.png")

    def test_ineligible_frame_still_checks_reference_scores(self):
        with self.assertRaisesRegex(ValueError, "Stored pytorch_logit reference differs"):
            self.check_stream([True, False, True], None, changed_reference=1)

    def test_legacy_frames_default_to_eligible(self):
        self.check_stream([None, None], "images/frame-0002.png")

    def test_nonboolean_eligibility_fails(self):
        with self.assertRaisesRegex(ValueError, "Inspection eligibility must be a boolean"):
            self.check_stream(["false"], None)


@unittest.skipIf(exporter is None, "Requires the export toolchain")
class ExportAssetIdentityTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.folder = Path(self.temporary.name)
        self.artifacts = {}
        for key, suffix, data in (("ncnn_weights", "bin", b"qualified-fp32-weights"),
                                  ("ncnn_graph", "param", b"qualified-graph")):
            (self.folder / f"model.ncnn.{suffix}").write_bytes(data)
            self.artifacts[key] = dict(path=f"published-model.{suffix}", bytes=len(data),
                                       sha256=hashlib.sha256(data).hexdigest())

    def test_exact_qualified_pair_passes(self):
        exporter.check_exported_assets(self.folder, self.artifacts)

    def test_same_size_changed_weights_fail_independently_of_score_tolerance(self):
        path = self.folder / "model.ncnn.bin"
        path.write_bytes(b"Q" + path.read_bytes()[1:])
        with self.assertRaisesRegex(ValueError, "Input does not match its manifest"):
            exporter.check_exported_assets(self.folder, self.artifacts)

    def test_same_size_changed_graph_fails(self):
        path = self.folder / "model.ncnn.param"
        path.write_bytes(b"Q" + path.read_bytes()[1:])
        with self.assertRaisesRegex(ValueError, "Input does not match its manifest"):
            exporter.check_exported_assets(self.folder, self.artifacts)

    def test_changed_weight_length_fails_even_with_matching_replacement_hash(self):
        path = self.folder / "model.ncnn.bin"
        path.write_bytes(path.read_bytes() + b"trailing")
        self.artifacts["ncnn_weights"]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        with self.assertRaisesRegex(ValueError, "Input does not match its manifest"):
            exporter.check_exported_assets(self.folder, self.artifacts)
