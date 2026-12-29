#!/usr/bin/env bash
# Reproduce yaruo-aa-195m (H100 v2 Champion — 1.3187 val BPC on 1.05M held-out tokens)
# Hardware: 1x H100 80GB SXM5 (~3.86h, ~70 GB peak VRAM)
set -euo pipefail

if [ ! -f data/train.bin ]; then
  python3 -m src.data --out-dir data
fi

python3 train.py \
  --preset 195m \
  --name yaruo-aa-195m \
  --data-dir data \
  --out-dir runs \
  "$@"
