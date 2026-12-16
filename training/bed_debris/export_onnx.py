"""Export the one-output alarm model for an eventual printer-side benchmark."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from training.bed_debris.dataset import IMAGE_HEIGHT, IMAGE_WIDTH
from training.bed_debris.model import create_model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = create_model(pretrained=False, pooling=checkpoint.get("pooling", "average"),
                         architecture=checkpoint.get("architecture", "mobilenet_v3_small"))
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    width, height = checkpoint.get("image_size", (IMAGE_WIDTH, IMAGE_HEIGHT))
    example = torch.zeros(1, 3, height, width)
    torch.onnx.export(model, example, args.output, opset_version=17,
                      input_names=["image"], output_names=["obstruction_logit"],
                      dynamic_axes={"image": {0: "batch"},
                                    "obstruction_logit": {0: "batch"}},
                      dynamo=False)
    print(args.output)


if __name__ == "__main__":
    main()
