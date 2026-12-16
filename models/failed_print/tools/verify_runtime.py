"""Convert the pinned failed-print ONNX model and verify NCNN parity."""

import argparse
import hashlib
from importlib.metadata import version
import io
import json
import math
from pathlib import Path
import shutil
import subprocess
import tempfile
from zipfile import ZipFile

import ncnn
import numpy as np
import onnx
from onnx import numpy_helper
import onnxruntime as ort
from PIL import Image


SOURCE = Path(__file__).resolve().parents[1] / "mobilenetv4-640x360"
LICENSE_FILES = ("LICENSE.md", "AGPL-3.0.txt", "APACHE-2.0.txt", "THIRD_PARTY_NOTICES.md")
NCNN_TOLERANCE = 0.01
EXPECTED_SCORES = {
    "red-failure.jpg": 0.8018513,
    "black-failure.jpg": 0.1042998,
    "normal-benchy.jpg": 0.0270549,
}


def verified_file(record):
    path = SOURCE / record.get("path", record.get("artifact"))
    if path.stat().st_size != record["bytes"]:
        raise ValueError(f"Size differs from manifest: {path}")
    if hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]:
        raise ValueError(f"SHA-256 differs from manifest: {path}")
    return path


def convert(model_path, folder):
    shutil.copyfile(model_path, folder / "model.onnx")
    subprocess.run(["pnnx", "model.onnx", "inputshape=[1,3,360,640]", "fp16=0"],
                   cwd=folder, check=True)
    net = ncnn.Net()
    net.opt.num_threads = 1
    if net.load_param(str(folder / "model.ncnn.param")) or net.load_model(str(folder / "model.ncnn.bin")):
        raise ValueError("NCNN cannot load the fresh conversion")
    return net


def verify(output, folder):
    manifest = json.loads((SOURCE / "manifest.json").read_text())
    model_path = verified_file(manifest)
    fixtures_path = verified_file(manifest["ci_fixtures"])
    model = onnx.load(str(model_path))
    onnx.checker.check_model(model)
    inputs = model.graph.input
    if len(inputs) != 1 or inputs[0].name != "input":
        raise ValueError("Unexpected ONNX input")
    shape = [d.dim_value for d in inputs[0].type.tensor_type.shape.dim]
    if shape != [1, 3, 360, 640]:
        raise ValueError(f"Unexpected input shape: {shape}")
    if "prob" not in {value.name for value in model.graph.output}:
        raise ValueError("Missing probability output")
    node = next(node for node in model.graph.node if node.name == "/Constant_7")
    tensor = next(attr.t for attr in node.attribute if attr.type == onnx.AttributeProto.TENSOR)
    normalizer = float(numpy_helper.to_array(tensor))
    if abs(normalizer - math.log(12 * 20)) > 1e-6:
        raise ValueError("Spatial pooling normalization is wrong for 640x360")

    for name in LICENSE_FILES:
        if not (SOURCE / "licenses" / name).is_file():
            raise ValueError(f"Missing license or notice: {name}")

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(model_path), sess_options=options,
                                   providers=["CPUExecutionProvider"])
    net = convert(model_path, folder)
    scores = {}
    with ZipFile(fixtures_path) as archive:
        if archive.testzip() is not None:
            raise ValueError("Damaged fixture archive")
        fixture_manifest = json.loads(archive.read("manifest.json"))
        if fixture_manifest["schema"] != 1 or len(fixture_manifest["frames"]) != 3:
            raise ValueError("Unexpected fixture manifest")
        for frame in fixture_manifest["frames"]:
            name = frame["path"]
            if name not in EXPECTED_SCORES or frame["printer"] != "K2 Plus":
                raise ValueError(f"Unexpected fixture: {name}")
            data = archive.read(name)
            if hashlib.sha256(data).hexdigest() != frame["sha256"]:
                raise ValueError(f"Fixture checksum failed: {name}")
            with Image.open(io.BytesIO(data)) as image:
                if (image.mode != "RGB" or image.size != (640, 360)
                        or image.getexif() or "icc_profile" in image.info):
                    raise ValueError(f"Unexpected fixture image: {name}")
                pixels = np.asarray(image, dtype=np.float32) / 255.0
            pixels = (pixels - np.array([.485, .456, .406], dtype=np.float32)) / np.array(
                [.229, .224, .225], dtype=np.float32)
            tensor = pixels.transpose(2, 0, 1)[None].copy()
            probability = float(session.run(["prob"], {"input": tensor})[0].item())
            if not math.isfinite(probability) or abs(probability - EXPECTED_SCORES[name]) > .02:
                raise ValueError(f"Inference regression for {name}: {probability}")
            with net.create_extractor() as extractor:
                if extractor.input("in0", ncnn.Mat(tensor[0]).clone()):
                    raise ValueError("NCNN rejected the input blob")
                status, result = extractor.extract("out0")
                if status or result.numpy().size != 1:
                    raise ValueError("NCNN must return one failure probability")
                ncnn_probability = float(result.numpy().item())
            delta = abs(probability - ncnn_probability)
            if not 0 <= ncnn_probability <= 1 or delta > NCNN_TOLERANCE:
                raise ValueError(f"NCNN parity failed for {name}: {probability} versus {ncnn_probability}")
            scores[name] = {"onnx": probability, "ncnn": ncnn_probability, "abs_delta": delta}
    if set(scores) != set(EXPECTED_SCORES):
        raise ValueError("Missing fixture scores")

    output.mkdir(parents=True, exist_ok=False)
    assets = {}
    for suffix in ("param", "bin"):
        destination = output / f"failed-print.{suffix}"
        shutil.copyfile(folder / f"model.ncnn.{suffix}", destination)
        assets[destination.name] = {
            "bytes": destination.stat().st_size,
            "sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
        }
    (output / "licenses").mkdir()
    for name in LICENSE_FILES:
        shutil.copyfile(SOURCE / "licenses" / name, output / "licenses" / name)
    receipt = {
        "schema": 1,
        "model_id": "failed-print",
        "source_onnx_sha256": manifest["sha256"],
        "fixtures_sha256": manifest["ci_fixtures"]["sha256"],
        "weights_license": manifest["weights_license"],
        "runtime_io": {"input_blob": "in0", "output_blob": "out0", "output_type": "failure_probability"},
        "contract": json.loads((SOURCE / "metadata.json").read_text()),
        "toolchain": {name: version(name) for name in ("pnnx", "ncnn", "onnx", "onnxruntime", "numpy", "pillow")},
        "assets": assets,
        "parity": {"fixture_scores": scores, "fixture_printer": "K2 Plus",
                   "abs_probability_tolerance": NCNN_TOLERANCE,
                   "max_abs_probability_delta": max(score["abs_delta"] for score in scores.values())},
        "qualification": "artifact and inference regression only; not a deployment approval or K2 Pro evaluation",
    }
    (output / "model-manifest.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(json.dumps(scores, sort_keys=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        verify(args.output, Path(directory))


if __name__ == "__main__":
    main()
