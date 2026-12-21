"""Reconstruct and verify the calibrated NCNN table without access to captures."""

import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
import onnx
from PIL import Image


TOOL_HASHES = {
    "ncnn2table": "0403a9b53d76aa7ffce43a50c48a8cbc398f95bf5dbb2c9ce6137fb8920ab23a",
    "ncnn2int8": "2c4b6453f0fdca9fedd42d71ffe1d1d72285481988b974c73f25a887704eaad6",
}
INT8_HASHES = {
    "param": "07e3d2b085f2455bb7014a87039ebf09859f781da417657c26f6f30ac0c1e088",
    "bin": "c43a5809e1b989ba7e6e9ae7ca4e643759db4084ed68eed7137a087a52d38478",
}


# Host NCNN INT8 arithmetic can vary across SIMD paths. Keep this regression
# check separate from the tight ONNX versus FP32 parity gate.
EXPECTED_INT8 = {
    "blue-benchy-late.jpg": .0520,
    "normal-benchy.jpg": .025391,
    "red-benchy-hull.jpg": .0408,
    "red-failure.jpg": .809793,
    "tall-blue-part.jpg": .14125,  # Midpoint of the observed 0.11448–0.16803 range.
}
THRESHOLD = .67
INT8_TOLERANCE = .03


def check_int8(name, control, candidate):
    if not 0 <= candidate <= 1 or abs(candidate - EXPECTED_INT8[name]) > INT8_TOLERANCE:
        raise ValueError(f"INT8 score regression for {name}: {candidate}")
    if (control >= .75) != (candidate >= THRESHOLD):
        raise ValueError(f"INT8 decision differs for {name}")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def restore_activations(table, scales):
    # ncnn2table writes per-channel weight scales and per-layer activations.
    # Retain only the weight rows from the synthetic input pass.
    remaining = scales.copy()
    rows = []
    for line in table.splitlines(keepends=True):
        name = line.split()[0]
        if "_param_" in name:
            rows.append(line)
        elif name in remaining:
            rows.append(f"{name} {remaining.pop(name):.6f} \n")
        else:
            raise ValueError(f"Unexpected activation: {name}")
    if remaining:
        raise ValueError(f"Unused activation scales: {sorted(remaining)}")
    return "".join(rows)


def quantize(folder, config, source_sha, tools):
    tools = tools.resolve()
    for name, expected in TOOL_HASHES.items():
        if digest(tools / name) != expected:
            raise ValueError(f"Unexpected NCNN converter: {name}")
    settings = json.loads(config.read_text())
    if settings["source_onnx_sha256"] != source_sha or len(settings["activation_scales"]) != 46:
        raise ValueError("Wrong failed-print calibration")

    # The pinned control stays intact. Replace only the trained projection.
    model = onnx.load(folder / "model.onnx")
    head = next(t for t in model.graph.initializer if t.name == "onnx::MatMul_578")
    weights = np.asarray(settings["classifier"], dtype=np.float32)
    if list(head.dims) != [1280, 1] or weights.shape != (1280,) or not np.isfinite(weights).all():
        raise ValueError("Invalid QAT classifier")
    head.CopyFrom(onnx.numpy_helper.from_array(weights[:, None], head.name))
    onnx.checker.check_model(model)
    onnx.save(model, folder / "qat.onnx")
    if digest(folder / "qat.onnx") != settings["qat_onnx_sha256"]:
        raise ValueError("QAT ONNX checksum mismatch")
    subprocess.run(["pnnx", "qat.onnx", "inputshape=[1,3,360,640]", "fp16=0"],
                   cwd=folder, check=True)
    if (digest(folder / "qat.ncnn.param") != digest(folder / "model.ncnn.param")
            or digest(folder / "qat.ncnn.bin") !=
            "bba1a5c89804c557f068c8158410df07c34e77b2bf7ef549302ae2e777f9a243"):
        raise ValueError("Unexpected QAT conversion")

    # The original projection's maximum was frozen in QAT. Recreate weight
    # scales from the control. All probe-derived activation rows are discarded.
    Image.new("RGB", (640, 360), (16, 24, 35)).save(folder / "probe.png")
    images = folder / "images.txt"
    images.write_text("probe.png\n")
    table = folder / "model.table"
    fp32 = ["model.ncnn.param", "model.ncnn.bin"]
    subprocess.run([tools / "ncnn2table", *fp32, images, table,
                    "mean=[123.675,116.28,103.53]", "norm=[0.017124754,0.017507003,0.017429194]",
                    "shape=[640,360,3]", "pixel=RGB", "thread=3", "method=kl"],
                   cwd=folder, check=True, stdout=subprocess.DEVNULL)
    table.write_text(restore_activations(table.read_text(), settings["activation_scales"]))
    if digest(table) != settings["table_sha256"]:
        raise ValueError("Calibration table checksum mismatch")
    subprocess.run([tools / "ncnn2int8", "qat.ncnn.param", "qat.ncnn.bin", "int8.param", "int8.bin", table],
                   cwd=folder, check=True)
    for suffix, expected in INT8_HASHES.items():
        if digest(folder / f"int8.{suffix}") != expected:
            raise ValueError(f"INT8 {suffix} differs from the ARM-tested candidate")
    return {"method": "classifier-qat", "qat_onnx_sha256": digest(folder / "qat.onnx"), "table_sha256": digest(table),
            "config_sha256": digest(config), "tools_sha256": TOOL_HASHES,
            "ncnn_release": "20261020"}
