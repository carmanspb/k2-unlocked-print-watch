"""Compare average and spatial LogSumExp pooling on one grouped research manifest.

Usage: python run_pool_ablation.py MANIFEST OUTPUT_DIR [--pipeline PIPELINE]
Generated checkpoints and predictions must be outside Git. This run is research
only when the manifest contains shared camera identities or gated sources.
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
    parser.add_argument("manifest")
    parser.add_argument("output")
    parser.add_argument("--pipeline", default=str(Path(__file__).with_name("pipeline.py")))
    args = parser.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    run(args.pipeline, "audit", args.manifest, out / "audit.json")
    for pooling in ("avg", "logsumexp"):
        root = out / pooling
        run(args.pipeline, "train", args.manifest, root / "head",
            "--stage", "head", "--classes", "spaghetti", "--pooling", pooling,
            "--epochs", "8", "--batch", "16", "--lr", "0.0001", "--seed", "42",
            "--research-shared-identities")
        weights = root / "finetune" / "best.pt"
        run(args.pipeline, "train", args.manifest, root / "finetune",
            "--stage", "finetune", "--classes", "spaghetti", "--pooling", pooling,
            "--initial", root / "head" / "best.pt", "--epochs", "5", "--batch", "8",
            "--lr", "0.00001", "--seed", "42", "--research-shared-identities")
        for split in ("val", "test"):
            predictions = root / f"{split}-pred.jsonl"
            run(args.pipeline, "predict", args.manifest, weights, predictions,
                "--split", split, "--device", "cuda")
            run(args.pipeline, "evaluate", predictions,
                root / f"{split}-evaluation.json", "--threshold", "0.5", "--consecutive", "3")
        run(args.pipeline, "export", weights, root / "model.onnx")


if __name__ == "__main__":
    main()
