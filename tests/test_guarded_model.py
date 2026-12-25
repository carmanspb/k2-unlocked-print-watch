"""A learned empty-bed filter must never increase the parent's debris score."""
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    import torch
    from torch import nn
    from training.bed_debris.model import GuardedBedModel
    from training.bed_debris.train import parse_args
except ImportError:
    torch = None


def small_parent():
    parent = nn.Module()
    parent.features = nn.Identity()
    parent.avgpool = nn.AdaptiveAvgPool2d(1)
    parent.classifier = nn.Sequential(nn.Linear(3, 4), nn.ReLU(),
                                      nn.Dropout(.2), nn.Linear(4, 1))
    return parent.eval()


@unittest.skipIf(torch is None, "Model test requires the export toolchain")
class GuardedModelTests(unittest.TestCase):
    def test_training_cli_accepts_guarded_checkpoint_architectures(self):
        for architecture in ("mobilenet_v3_small_guarded", "mobilenet_v3_small_guarded_plate",
                             "mobilenet_v3_small_guarded_spatial"):
            with self.subTest(architecture=architecture), patch("sys.argv", [
                "train", "--labels", "labels.jsonl", "--image-root", "images",
                "--output", "output", "--architecture", architecture,
                "--pooling", "maximum", "--init-checkpoint", "parent.pt",
            ]):
                args = parse_args()
                self.assertEqual(args.architecture, architecture)
                self.assertEqual(args.init_checkpoint, Path("parent.pt"))

    def test_parent_score_is_preserved_or_reduced(self):
        parent = small_parent()
        model = GuardedBedModel(parent).eval()
        inputs = torch.arange(3 * 8 * 8, dtype=torch.float32).reshape(1, 3, 8, 8) / 255
        with torch.no_grad():
            pooled = torch.flatten(parent.avgpool(inputs), 1)
            expected = parent.classifier(pooled)
            model.empty_filter.weight.zero_()
            model.empty_filter.bias.fill_(100)
            self.assertTrue(torch.equal(model(inputs), expected))
            model.empty_filter.bias.fill_(-100)
            self.assertTrue(torch.equal(model(inputs), torch.full_like(expected, -100)))

    def test_plate_filter_does_not_increase_previous_guard_score(self):
        parent = small_parent()
        previous = GuardedBedModel(parent).eval()
        candidate = GuardedBedModel(parent, plate_filter=True).eval()
        candidate.empty_filter.load_state_dict(previous.empty_filter.state_dict())
        image = torch.ones(2, 3, 8, 8)
        with torch.no_grad():
            expected = previous(image)
            candidate.plate_filter.weight.zero_()
            candidate.plate_filter.bias.fill_(100)
            self.assertTrue(torch.equal(candidate(image), expected))
            candidate.plate_filter.bias.fill_(-100)
            self.assertTrue(torch.equal(candidate(image), torch.full_like(expected, -100)))


if __name__ == "__main__":
    unittest.main()
