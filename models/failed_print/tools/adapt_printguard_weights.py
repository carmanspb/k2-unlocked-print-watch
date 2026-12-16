"""Adapt MobileNetV4 with PrintGuard Light weights to a 640x360 full frame.

Only the fixed input dimensions and spatial-pooling normalization change.
The trained parameter tensors stay byte-for-byte unchanged. The output
remains subject to PrintGuard's AGPL-3.0-only or written commercial license.
"""

import argparse
import hashlib
import math
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

SOURCE_SHA256 = "068811f1e929406669c514fe4793c54f816ba6eaafb3f082185d463bab893a42"
SOURCE_COUNT = 8 * 8
TARGET_COUNT = 12 * 20


def adapt(source, output):
    if hashlib.sha256(source.read_bytes()).hexdigest() != SOURCE_SHA256:
        raise ValueError("Source must be the pinned PrintGuard Light weights")
    model = onnx.load(str(source))
    shape = model.graph.input[0].type.tensor_type.shape.dim
    if [dimension.dim_value for dimension in shape] != [1, 3, 256, 256]:
        raise ValueError("Unexpected source input dimensions")
    node = next(n for n in model.graph.node if n.name == "/Constant_7")
    attribute = next(a for a in node.attribute if a.type == onnx.AttributeProto.TENSOR)
    old_value = float(numpy_helper.to_array(attribute.t))
    if abs(old_value - math.log(SOURCE_COUNT)) > 1e-6:
        raise ValueError("Unexpected source spatial normalization")
    shape[2].dim_value, shape[3].dim_value = 360, 640
    attribute.t.CopyFrom(numpy_helper.from_array(
        np.asarray(math.log(TARGET_COUNT), dtype=np.float32)))
    onnx.checker.check_model(model)
    output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(output))
    print(hashlib.sha256(output.read_bytes()).hexdigest())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source_onnx", type=Path)
    parser.add_argument("output_onnx", type=Path)
    args = parser.parse_args()
    adapt(args.source_onnx, args.output_onnx)


if __name__ == "__main__":
    main()
