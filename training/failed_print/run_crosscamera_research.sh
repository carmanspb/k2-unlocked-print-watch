#!/usr/bin/env bash
set -euo pipefail

# Research only: this manifest includes SKZ CC BY-SA and EmptyDeck CC BY-NC.
# Start from the pinned Apache-2.0 ImageNet checkpoint, never prior research weights.
manifest=${1:?Usage: run_crosscamera_research.sh MANIFEST OUTPUT_DIR}
output=${2:?Usage: run_crosscamera_research.sh MANIFEST OUTPUT_DIR}
mkdir -p "$output"
python training/failed_print/pipeline.py audit "$manifest" "$output/audit.json"
python training/failed_print/pipeline.py train "$manifest" "$output/head" \
  --stage head --classes spaghetti,detachment --epochs 8 --batch 16 --lr 0.0001 \
  --seed 42 --research-shared-identities
python training/failed_print/pipeline.py train "$manifest" "$output/finetune" \
  --stage finetune --classes spaghetti,detachment --initial "$output/head/best.pt" \
  --epochs 5 --batch 8 --lr 0.00001 --seed 42 --research-shared-identities
for split in val test; do
  python training/failed_print/pipeline.py predict "$manifest" "$output/finetune/best.pt" \
    "$output/$split-pred.jsonl" --split "$split" --device cuda
  python training/failed_print/pipeline.py evaluate "$output/$split-pred.jsonl" \
    "$output/$split-evaluation.json" --threshold 0.5 --consecutive 3
done
