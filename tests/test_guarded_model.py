"""Parent-score bounds, camera masks, and single obstruction outputs."""
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    import torch
    from torch import nn
    from training.bed_debris.model import GuardedBedModel, create_model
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
                             "mobilenet_v3_small_guarded_spatial",
                             "mobilenet_v3_small_guarded_spatial_masked",
                             "mobilenet_v3_small_spatial_masked",
                             "mobilenet_v3_small_spatial_bed_roi"):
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

    def test_parked_head_pixels_cannot_change_output_or_reach_backbone(self):
        model = GuardedBedModel(small_parent(), parked_head_mask=True).eval()
        image = torch.randn(2, 3, 360, 640)
        changed = image.clone()
        changed[:, :, :96, 384:] = 100
        seen = []
        hook = model.features.register_forward_pre_hook(
            lambda module, inputs: seen.append(inputs[0].clone()))
        try:
            with torch.no_grad():
                self.assertTrue(torch.equal(model(image), model(changed)))
        finally:
            hook.remove()
        self.assertTrue(torch.equal(seen[0], seen[1]))
        self.assertEqual(torch.count_nonzero(seen[0][:, :, :96, 384:]).item(), 0)
        self.assertTrue(torch.equal(seen[0][:, :, :96, :384], image[:, :, :96, :384]))
        self.assertTrue(torch.equal(seen[0][:, :, 96:, :], image[:, :, 96:, :]))

    def test_parked_head_mask_rejects_other_camera_dimensions(self):
        model = GuardedBedModel(small_parent(), parked_head_mask=True).eval()
        with self.assertRaisesRegex(ValueError, "640x360"):
            model(torch.zeros(1, 3, 180, 320))

    def test_masked_architecture_keeps_checkpoint_keys_and_single_output(self):
        previous = create_model(pretrained=False, pooling="maximum",
                                architecture="mobilenet_v3_small_guarded_spatial")
        candidate = create_model(pretrained=False, pooling="maximum",
                                 architecture="mobilenet_v3_small_guarded_spatial_masked")
        candidate.load_state_dict(previous.state_dict())
        candidate.eval()
        with torch.no_grad():
            self.assertEqual(candidate(torch.zeros(1, 3, 360, 640)).shape, (1, 1))
        self.assertTrue(candidate.parked_head_mask)

    def test_spatial_only_checkpoint_restores_masked_single_output(self):
        architecture = "mobilenet_v3_small_spatial_masked"
        model = create_model(pretrained=False, pooling="maximum", architecture=architecture)
        restored = create_model(pretrained=False, pooling="maximum", architecture=architecture)
        restored.load_state_dict(model.state_dict())
        restored.eval()
        image = torch.randn(1, 3, 360, 640)
        changed = image.clone()
        changed[:, :, :96, 384:] = -100
        with torch.no_grad():
            output = restored(image)
            self.assertEqual(output.shape, (1, 1))
            self.assertTrue(torch.equal(output, restored(changed)))
        self.assertFalse(any("classifier" in key or "empty_filter" in key
                             for key in restored.state_dict()))

    def test_spatial_only_model_rejects_average_pooling(self):
        with self.assertRaisesRegex(ValueError, "maximum pooling"):
            create_model(pretrained=False, pooling="average",
                         architecture="mobilenet_v3_small_spatial_masked")

    def test_rear_bed_mask_preserves_checkpoint_and_visible_pixels(self):
        previous = create_model(pretrained=False, pooling="maximum",
                                architecture="mobilenet_v3_small_spatial_masked")
        model = create_model(pretrained=False, pooling="maximum",
                             architecture="mobilenet_v3_small_spatial_bed_roi").eval()
        model.load_state_dict(previous.state_dict(), strict=True)
        self.assertNotIn("input_mask", model.state_dict())
        self.assertEqual(model.input_mask[0, 0, 99, 0].item(), 0)
        self.assertEqual(model.input_mask[0, 0, 100, 0].item(), 1)
        self.assertEqual(model.input_mask[0, 0, 52, 322].item(), 0)
        self.assertEqual(model.input_mask[0, 0, 53, 322].item(), 1)
        image = torch.randn(1, 3, 360, 640)
        excluded = (model.input_mask == 0).expand_as(image)
        changed = image.clone().masked_fill_(excluded, 100)
        seen = []
        hook = model.features.register_forward_pre_hook(
            lambda module, inputs: seen.append(inputs[0].clone()))
        try:
            with torch.no_grad():
                output = model(image)
                self.assertEqual(output.shape, (1, 1))
                self.assertTrue(torch.equal(output, model(changed)))
        finally:
            hook.remove()
        self.assertTrue(torch.equal(seen[0], seen[1]))
        self.assertTrue(torch.equal(seen[0][~excluded], image[~excluded]))
        self.assertEqual(torch.count_nonzero(seen[0][excluded]).item(), 0)

    def test_rear_bed_mask_rejects_wrong_shape_and_pooling(self):
        model = create_model(pretrained=False, pooling="maximum",
                             architecture="mobilenet_v3_small_spatial_bed_roi")
        with self.assertRaisesRegex(ValueError, "640x360"):
            model(torch.zeros(1, 3, 180, 320))
        with self.assertRaisesRegex(ValueError, "maximum pooling"):
            create_model(pretrained=False, pooling="average",
                         architecture="mobilenet_v3_small_spatial_bed_roi")


if __name__ == "__main__":
    unittest.main()
