"""Spatial evidence must be coherent and preserve the parent score bound."""
import unittest

try:
    import torch
    from torch import nn
    from training.bed_debris.model import GuardedBedModel, SpatialEvidenceHead, create_model
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "Model test requires the export toolchain")
class SpatialModelTests(unittest.TestCase):
    def test_evidence_must_share_a_location(self):
        head = SpatialEvidenceHead().eval()
        with torch.no_grad():
            for parameter in head.parameters():
                parameter.zero_()
            head[0].weight[0, :2, 1, 1] = 1
            head[0].bias[0] = -1.5
            head[2].weight[0, 0, 0, 0] = 1
            separated = torch.zeros(1, 96, 12, 20)
            separated[0, 0, 5, 5] = 1
            separated[0, 1, 5, 10] = 1
            together = torch.zeros_like(separated)
            together[0, :2, 5, 5] = 1
            self.assertTrue(torch.equal(separated.amax((2, 3)), together.amax((2, 3))))
            self.assertLess(head(separated).item(), 0)
            self.assertGreater(head(together).item(), 0)
            self.assertEqual(head(together).shape, (1, 1))

    def test_spatial_filter_preserves_or_reduces_parent_score(self):
        parent = nn.Module()
        parent.features = nn.Sequential(nn.Identity(), nn.Identity())
        parent.avgpool = nn.AdaptiveMaxPool2d(1)
        parent.classifier = nn.Sequential(nn.Linear(96, 4), nn.Hardswish(), nn.Linear(4, 1))
        reference = GuardedBedModel(parent, plate_filter=True).eval()
        candidate = GuardedBedModel(parent, plate_filter=True, spatial_filter=True).eval()
        candidate.empty_filter.load_state_dict(reference.empty_filter.state_dict())
        candidate.plate_filter.load_state_dict(reference.plate_filter.state_dict())
        image = torch.ones(2, 96, 12, 20)
        with torch.no_grad():
            expected = reference(image)
            candidate.spatial_filter[2].weight.zero_()
            candidate.spatial_filter[2].bias.fill_(100)
            self.assertTrue(torch.equal(candidate(image), expected))
            candidate.spatial_filter[2].bias.fill_(-100)
            self.assertTrue(torch.equal(candidate(image), torch.full_like(expected, -100)))

    def test_checkpoint_factory_retains_existing_layers(self):
        parent = create_model(pretrained=False, pooling="maximum",
                              architecture="mobilenet_v3_small_guarded_plate")
        candidate = create_model(pretrained=False, pooling="maximum",
                                 architecture="mobilenet_v3_small_guarded_spatial")
        missing, unexpected = candidate.load_state_dict(parent.state_dict(), strict=False)
        self.assertFalse(unexpected)
        self.assertTrue(missing)
        self.assertTrue(all(key.startswith("spatial_filter.") for key in missing))


if __name__ == "__main__":
    unittest.main()
