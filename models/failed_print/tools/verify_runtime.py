"""Convert the pinned failed-print ONNX model and verify FP32 parity and INT8 decisions."""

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

from quantize import INT8_TOLERANCE, THRESHOLD, check_int8, quantize


SOURCE = Path(__file__).resolve().parents[1] / "mobilenetv4-640x360"
LICENSE_FILES = ("LICENSE.md", "AGPL-3.0.txt", "APACHE-2.0.txt", "THIRD_PARTY_NOTICES.md")
NCNN_TOLERANCE = 0.01
EXPECTED_SCORES = {
    "blue-benchy-late.jpg": 0.0362209,
    "normal-benchy.jpg": 0.0270549,
    "red-benchy-hull.jpg": 0.0370958,
    "red-failure.jpg": 0.8018513,
    "tall-blue-part.jpg": 0.1093815,
}


def verified_file(record):
    path = SOURCE / record.get("path", record.get("artifact"))
    if path.stat().st_size != record["bytes"]:
        raise ValueError(f"Size differs from manifest: {path}")
    if hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]:
        raise ValueError(f"SHA-256 differs from manifest: {path}")
    return path


def load_net(folder, prefix):
    net = ncnn.Net()
    net.opt.num_threads = 1
    if net.load_param(str(folder / f"{prefix}.param")) or net.load_model(str(folder / f"{prefix}.bin")):
        raise ValueError(f"NCNN cannot load {prefix}")
    return net


def score(net, tensor):
    with net.create_extractor() as extractor:
        if extractor.input("in0", ncnn.Mat(tensor[0]).clone()):
            raise ValueError("NCNN rejected the input blob")
        status, result = extractor.extract("out0")
        if status or result.numpy().size != 1:
            raise ValueError("NCNN must return one failure probability")
        return float(result.numpy().item())


def convert(model_path, folder):
    shutil.copyfile(model_path, folder / "model.onnx")
    subprocess.run(["pnnx", "model.onnx", "inputshape=[1,3,360,640]", "fp16=0"],
                   cwd=folder, check=True)
    return load_net(folder, "model.ncnn")


def validate_source():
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
    return manifest, model_path, fixtures_path, session


def verify(output, folder, precision, tools):
    manifest, model_path, fixtures_path, session = validate_source()
    net = convert(model_path, folder)
    for suffix, expected in {
        "bin": "e74ce1920c1dd9e82821a9ce5612ca5f775693433284afb16bf5cb2b01678a07",
        "param": "9aab1dea832e7fb84ab02bf831d0a41e57971698773dfecc296dbcad372541ba",
    }.items():
        if hashlib.sha256((folder / f"model.ncnn.{suffix}").read_bytes()).hexdigest() != expected:
            raise ValueError("Unexpected FP32 conversion")
    candidate = calibration = None
    prefix = "model.ncnn"
    if precision == "int8":
        calibration = quantize(folder, SOURCE / "classifier-qat.json", manifest["sha256"],
                               tools)
        prefix = "int8"
        candidate = load_net(folder, prefix)
    scores, quantized_scores = compare_fixtures(fixtures_path, session, net, candidate)
    write_assets(output, folder, prefix, manifest, scores, quantized_scores, calibration)
    print(json.dumps({"fp32": scores, "int8": quantized_scores}, sort_keys=True))


def compare_fixtures(fixtures_path, session, net, candidate):
    scores = {}
    quantized_scores = {}
    with ZipFile(fixtures_path) as archive:
        if archive.testzip() is not None:
            raise ValueError("Damaged fixture archive")
        fixture_manifest = json.loads(archive.read("manifest.json"))
        members = archive.namelist()
        expected_members = {"manifest.json", *EXPECTED_SCORES}
        if len(members) != len(expected_members) or set(members) != expected_members:
            raise ValueError("Unexpected files in the fixture archive")
        if fixture_manifest["schema"] != 1 or len(fixture_manifest["frames"]) != len(EXPECTED_SCORES):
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
            ncnn_probability = score(net, tensor)
            if candidate is not None:
                measured = score(candidate, tensor)
                check_int8(name, ncnn_probability, measured)
                quantized_scores[name] = {"probability": measured,
                                          "delta_from_fp32": measured - ncnn_probability}
            delta = abs(probability - ncnn_probability)
            if not 0 <= ncnn_probability <= 1 or delta > NCNN_TOLERANCE:
                raise ValueError(f"NCNN parity failed for {name}: {probability} versus {ncnn_probability}")
            scores[name] = {"onnx": probability, "ncnn": ncnn_probability, "abs_delta": delta}
    if set(scores) != set(EXPECTED_SCORES):
        raise ValueError("Missing fixture scores")
    return scores, quantized_scores


def write_assets(output, folder, prefix, manifest, scores, quantized_scores, calibration):
    output.mkdir(parents=True, exist_ok=False)
    assets = {}
    for suffix in ("param", "bin"):
        destination = output / f"failed-print.{suffix}"
        shutil.copyfile(folder / f"{prefix}.{suffix}", destination)
        assets[destination.name] = {
            "bytes": destination.stat().st_size,
            "sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
        }
    (output / "licenses").mkdir()
    for name in LICENSE_FILES:
        shutil.copyfile(SOURCE / "licenses" / name, output / "licenses" / name)
    receipt = {
        "schema": 1,
        "precision": "int8" if calibration else "fp32",
        "model_id": "failed-print",
        "source_onnx_sha256": manifest["sha256"],
        "fixtures_sha256": manifest["ci_fixtures"]["sha256"],
        "weights_license": manifest["weights_license"],
        "runtime_io": {"input_blob": "in0", "output_blob": "out0", "output_type": "failure_probability"},
        "contract": json.loads((SOURCE / "metadata.json").read_text()),
        "toolchain": {name: version(name) for name in ("pnnx", "ncnn", "onnx", "onnxruntime", "numpy", "pillow")},
        "assets": assets,
        "parity": {"comparison": "onnx_vs_ncnn_fp32", "fixtures": sorted(scores), "fixture_printer": "K2 Plus",
                   "abs_probability_tolerance": NCNN_TOLERANCE},
        "qualification": "artifact and inference regression only; not a deployment approval or K2 Pro evaluation",
    }
    if calibration:
        # Host SIMD paths can change probabilities. Keep measurements in the CI log.
        decisions = {name: score["probability"] >= THRESHOLD for name, score in quantized_scores.items()}
        receipt["quantization"] = {**calibration, "fixture_decisions": decisions,
                                   "control_threshold": .75, "threshold": THRESHOLD, "decision_flips": 0,
                                   "host_score_tolerance": INT8_TOLERANCE}
    (output / "model-manifest.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--precision", choices=("fp32", "int8"), default="int8")
    parser.add_argument("--tools", type=Path, help="Pinned NCNN converter bin directory")
    args = parser.parse_args()
    if args.precision == "int8" and not args.tools:
        parser.error("INT8 requires --tools")
    with tempfile.TemporaryDirectory() as directory:
        verify(args.output, Path(directory), args.precision, args.tools)


if __name__ == "__main__":
    main()
