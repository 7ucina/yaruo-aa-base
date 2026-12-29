#!/usr/bin/env bash
# Reproduce yaruo-aa-63m (A100 v1 Champion — 1.3946 val BPC on 1.05M held-out tokens)
# Hardware: 1x A100 80GB PCIe (~3.23h, ~20 GB peak VRAM)
set -euo pipefail

if [ ! -f data/train.bin ]; then
  python3 -m src.data --out-dir data
fi

python3 train.py \
  --preset 63m \
  --name yaruo-aa-63m \
  --data-dir data \
  --out-dir runs \
  "$@"
