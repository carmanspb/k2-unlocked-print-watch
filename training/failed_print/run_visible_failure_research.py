"""Reproduce the binary visible-failure experiment from a reviewed source manifest.

The input, output, and every generated artifact must stay outside Git. The
source mix in the current research run is not cleared for commercial release.
"""

import argparse
from pathlib import Path
import subprocess
import sys


def run(*args):
    print("RUN", *args, flush=True)
    subprocess.run([sys.executable, *map(str, args)], check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source_manifest")
    parser.add_argument("output_dir")
    parser.add_argument("--pipeline", default=str(Path(__file__).with_name("pipeline.py")))
    args = parser.parse_args()
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / "manifest.jsonl"
    run(Path(__file__).with_name("make_visible_failure_manifest.py"), args.source_manifest, manifest)
    run(args.pipeline, "audit", manifest, output / "audit.json")
    head = output / "head"
    fine = output / "finetune"
    common = ("--classes", "visible_failure", "--pooling", "avg", "--seed", "42",
              "--research-shared-identities", "--source-balanced")
    run(args.pipeline, "train", manifest, head, "--stage", "head", "--epochs", "8",
        "--batch", "16", "--lr", "0.0001", *common)
    run(args.pipeline, "train", manifest, fine, "--stage", "finetune", "--initial",
        head / "best.pt", "--epochs", "5", "--batch", "8", "--lr", "0.00001", *common)
    for split in ("val", "test"):
        pred = fine / f"{split}-pred.jsonl"
        run(args.pipeline, "predict", manifest, fine / "best.pt", pred, "--split", split)
        run(args.pipeline, "evaluate", pred, fine / f"{split}-eval.json",
            "--threshold", "0.5", "--consecutive", "3")
    run(args.pipeline, "export", fine / "best.pt", fine / "model.onnx")


if __name__ == "__main__":
    main()
