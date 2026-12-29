# yaruo-aa-base

Character-level 2D-RoPE language models trained from scratch to generate Japanese **Shift_JIS ASCII Art (AA)** on [`1anon8anon1/yaruo-mlt-aa`](https://huggingface.co/datasets/1anon8anon1/yaruo-mlt-aa) (1.66B characters across 2.38M AA pieces).

Pretrained weights for both models (`yaruo-aa-195m` and `yaruo-aa-63m`) are hosted on HuggingFace at **[`7ucina/yaruo-aa-base`](https://huggingface.co/7ucina/yaruo-aa-base)** and download automatically when running `sample.py` or `generate_gallery.py`.

---

## Showcase

> **Why authentic rendering matters:** Japanese Shift_JIS AA is drawn for **proportional MS PGothic (`16px` font / `18px` line-height)**, not monospace fonts. This repository bundles the public-domain [`Saitamaar.ttf`](fonts/Saitamaar.ttf) font for both pixel-accurate 2D RoPE coordinates and PNG rendering.

### `yaruo-aa-195m` (H100 v2 — `1.3187` BPC)

![yaruo-aa-195m Showcase](assets/showcase_195m.png)

### `yaruo-aa-63m` (A100 v1 — `1.3946` BPC)

![yaruo-aa-63m Showcase](assets/showcase_63m.png)

---

## Models & Benchmarks

Evaluated on 512 non-overlapping held-out validation windows (`1,048,576` tokens):

| Model | Total Params (Non-Emb) | Arch (`d` / `H` / `L` / `d_ff`) | 2D RoPE | QK-Norm | Doc-Mask | Tokens (Epochs) | Hardware & Time | Val BPC (512-win) | Char PPL | Art-Only BPC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`yaruo-aa-195m`** | `195.1M` (`184.1M`) | `768 / 12 / 24 / 2048` | `2d_mspgothic` (`px/5.5`) | Yes | `p=0.25` | `1.51B` (`0.91` ep) | 1× H100 SXM5 (`3.86h`) | **`1.3187`** | **`2.494`** | **`1.3526`** |
| **`yaruo-aa-63m`** | `62.9M` (`55.6M`) | `512 / 8 / 16 / 1408` | `2d_eaw` (`1 / 2`) | No | `0.0` | `1.44B` (`0.87` ep) | 1× A100 PCIe (`3.23h`) | **`1.3946`** | **`2.629`** | **`1.4320`** |

### Key Architecture & Training Choices
- **Proportional 2D RoPE (`2d_mspgothic`):** Splits RoPE dimensions 50/50 between vertical row index `r` and horizontal pixel advance `c` measured directly from `Saitamaar.ttf` (exact MS PGothic glyph widths scaled by `1 / 5.5` so a half-width space ≈ `1.0` and a full-width space ≈ `2.0`). Replaces coarse East Asian Width (`2d_eaw`) used in the 63M v1 model and improves validation BPC by `-0.015`.
- **Dense Transformer + Block Attention Residuals (`S_depth = 2`):** Learned depth-wise attention (`DepthMix`) over cached layer blocks (`S_depth = 2`) plus per-head sigmoid attention gating and SwiGLU FFNs.
- **Per-Head `QK-Norm` + Mixed Document Masking (`p = 0.25`):** Enables a higher stable Muon peak learning rate (`3.5e-3`) while keeping consecutive AA poses in context 75% of the time and enforcing strict `<BOS>` document boundaries 25% of the time.
- **Optimizer & Schedule:** Moonlight Muon (Newton–Schulz orthogonalized updates on 2D hidden weights) + AdamW (embeddings, LM head, norms) with `1 - sqrt` Warmup-Stable-Decay (`WSD`) in `bfloat16`.

---

## Quickstart

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Sample Art (Auto-Downloads from HuggingFace)

```bash
# Default recommended settings: warm temperature + min-p (T=1.03, min_p=0.03)
python sample.py \
  --model 195m \
  --prompt "2ch/モナー派生/クマー | クマー04（その他派生）" \
  --seed 8000 \
  --render outputs/kuma.png

# Calm portrait preset (T=0.97, min_p=0.018)
python sample.py \
  --model 195m \
  --prompt "は行/ふ/プリキュア/07スマイルプリキュア/日野あかね | 日野あかね02（別衣装）" \
  --temperature 0.97 --min-p 0.018 --seed 8103 \
  --render outputs/akane.png

# Unconditional generation from the 63M model (omit --prompt)
python sample.py --model 63m --temperature 1.00 --min-p 0.0 --top-p 0.99 --seed 1016 --render outputs/uncond.png
```

> **Decoding tip:** Shift_JIS AA contains long whitespace margins where low temperatures (`T <= 0.93`) or aggressive `top_p <= 0.92` can trigger horizontal space loops. Using **`T = 1.03, min_p = 0.03`** (all-rounder) or **`T = 0.97, min_p = 0.018`** (calm portraits) breaks vertical row-copy loops while clipping glitch characters.

### 3. Generate Galleries or Reproduce the Showcase

```bash
# Sample our curated showcase gallery recipes for both models (or --showcase 195m / --showcase 63m)
python generate_gallery.py --showcase all --out-dir outputs/showcase

# Generate a fresh 8-piece gallery from either model with a custom seed
python generate_gallery.py --model 195m --seed 1234 --out-dir outputs/my_gallery
python generate_gallery.py --model 63m  --seed 1234 --out-dir outputs/my_gallery
```

### 4. Train Either Model from Scratch

Both scripts automatically download and tokenize `1anon8anon1/yaruo-mlt-aa` into `data/` on first run:

```bash
# Train yaruo-aa-195m (1x H100 80GB SXM5, ~3.86h, ~70 GB peak VRAM)
./scripts/train_195m.sh

# Train yaruo-aa-63m (1x A100 80GB PCIe, ~3.23h, ~20 GB peak VRAM)
./scripts/train_63m.sh

# Or customize any hyperparameter directly via train.py (e.g. smaller GPU with --grad-ckpt)
python train.py --preset 195m --batch-size 8 --grad-accum 4 --grad-ckpt
```

---

## Repository Structure

```text
yaruo-aa-base/
├── train.py                  # Unified trainer (--preset 195m | 63m)
├── sample.py                 # Fast batched KV-cached sampler with HF auto-download
├── generate_gallery.py       # Custom gallery generator & --showcase mode
├── scripts/
│   ├── train_195m.sh         # Exact yaruo-aa-195m (H100 v2) training script
│   └── train_63m.sh          # Exact yaruo-aa-63m (A100 v1) training script
├── src/
│   ├── model.py              # 2D-RoPE Dense Transformer + Block AttnRes + QK-Norm
│   ├── optimizer.py          # Moonlight Muon + AdamW + WSD LR schedules
│   ├── data.py               # Dataset builder (1anon8anon1/yaruo-mlt-aa) & prefetch loader
│   └── render.py             # Authentic Saitamaar (16px/18px) PNG & grid renderer
├── fonts/
│   └── Saitamaar.ttf         # Public-domain MS PGothic-compatible AA font
├── assets/
│   ├── showcase_195m.png     # Curated 8-piece 195M showcase grid
│   ├── showcase_63m.png      # Curated 2-piece 63M showcase grid
│   └── showcase/             # Individual full-resolution showcase PNGs
├── requirements.txt
└── LICENSE
```

---

## Credits & License

- **Code & Weights:** [Apache License 2.0](LICENSE)
- **Dataset:** [`1anon8anon1/yaruo-mlt-aa`](https://huggingface.co/datasets/1anon8anon1/yaruo-mlt-aa)
- **Font:** [`Saitamaar.ttf`](https://github.com/asciiart-development/SaitamaarFont) (Public Domain / CC0 MS PGothic-compatible AA font)
