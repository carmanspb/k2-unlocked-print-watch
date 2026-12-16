#!/usr/bin/env bash
set -euo pipefail

# Research only: the manifest includes SKZ Platform CC BY-SA images and
# shared source identities. Never use these weights for a release model.
manifest=${1:?Usage: run_expanded_research.sh MANIFEST OUTPUT_DIR}
output=${2:?Usage: run_expanded_research.sh MANIFEST OUTPUT_DIR}
mkdir -p "$output"
python training/failed_print/pipeline.py audit "$manifest" "$output/audit.json"
python training/failed_print/pipeline.py train "$manifest" "$output/head" \
  --stage head --classes spaghetti --epochs 8 --batch 16 --lr 0.0001 \
  --seed 42 --research-shared-identities
python training/failed_print/pipeline.py train "$manifest" "$output/finetune" \
  --stage finetune --classes spaghetti --initial "$output/head/best.pt" \
  --epochs 5 --batch 8 --lr 0.00001 --seed 42 --research-shared-identities
python training/failed_print/pipeline.py predict "$manifest" "$output/finetune/best.pt" \
  "$output/val-pred.jsonl" --split val --device cuda
python training/failed_print/pipeline.py evaluate "$output/val-pred.jsonl" \
  "$output/val-evaluation.json" --threshold 0.5 --consecutive 3
python training/failed_print/pipeline.py predict "$manifest" "$output/finetune/best.pt" \
  "$output/test-pred.jsonl" --split test --device cuda
python training/failed_print/pipeline.py evaluate "$output/test-pred.jsonl" \
  "$output/test-evaluation.json" --threshold 0.5 --consecutive 3
