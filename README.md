# yaruo-aa-base

Two language models trained from scratch to draw Japanese **Shift_JIS ASCII art (AA)** one character at a time.

<p align="center">
  <a href="assets/showcase/01_195m_yukkuri_duo.png"><img src="assets/showcase/01_195m_yukkuri_duo.png" width="680" alt="Yukkuri Reimu and Marisa under a speech bubble that says ゆっくりしていってね！！！ (Take it easy!!!), drawn by the 195M model"></a>
</p>

[Quickstart](#quickstart) · [Gallery](#gallery) · [How it works](#how-it-works) · [Results](#results) · [Training](#training) · [Weights](https://huggingface.co/7ucina/yaruo-aa-base) · [Dataset](https://huggingface.co/datasets/1anon8anon1/yaruo-mlt-aa)

In the [Saitamaar font](fonts/Saitamaar.ttf) at 16 px, `...` spans 9 pixels and `///` spans 24. Both are three characters long. That 15-pixel difference shifts every stroke that follows. The 195M model tracks each character’s row and **horizontal position in pixels** so it can line up strokes across rows.

## Quickstart

```bash
git clone https://github.com/7ucina/yaruo-aa-base.git
cd yaruo-aa-base
python3 -m pip install -r requirements.txt
```

Draw four variations of Kuma the bear with the 195M model.

```bash
python3 sample.py --model 195m \
  --prompt "2ch/モナー派生/クマー | クマー04（その他派生）" \
  --n 4 --seed 8000 --max-tokens 1500 --render outputs/kuma.png
```

**Open `outputs/kuma_1.png` through `outputs/kuma_4.png`** to see the intended spacing. The sampler also prints the text, but most terminals use a monospaced font that shifts the strokes out of place.

The first run downloads the vocabulary and selected weights from Hugging Face (390 MB for 195M, 126 MB for 63M). Sampling uses CUDA when available and falls back to CPU. You can try either model without downloading the training dataset.

Prompts use the dataset’s `category | mlt_name` header format. Try a [different header](generate_gallery.py), change the seed for new variations, or omit `--prompt` to let the model pick a subject.

<details>
<summary>Try the “Take it easy!!!” example</summary>

This uses the prompt and seed for the opening image. The same seed can produce different drawings on CPU and GPU.

```bash
python3 sample.py --model 195m --seed 8001 \
  --prompt "2ch/元ネタ有り/ゆっくり/ゆっくりその他 | ゆっくり：博麗霊夢と霧雨魔理沙1" \
  --render outputs/yukkuri.png
```

</details>

<details>
<summary>Sampling settings and troubleshooting</summary>

| Goal | What to try |
| :--- | :--- |
| Start with the defaults | `--temperature 1.03 --min-p 0.03` |
| Draw a calmer portrait | `--temperature 0.97 --min-p 0.018` |
| Finish a drawing marked `MAX` | Raise `--max-tokens` from the default of 950. The prompt and drawing share a 2,048-token context. |
| Reduce repeated spaces or rows | Return to `--temperature 1.03 --min-p 0.03 --top-p 1.0`. |
| Try the smaller model | `--model 63m` |

</details>

## Gallery

These are hand-picked samples. Quality varies from seed to seed, which is why the quickstart draws four at once. Select any drawing to see it at full resolution.

<table>
  <tr>
    <td width="50%" align="center"><a href="assets/showcase/02_195m_akane_portrait.png"><img src="assets/showcase/02_195m_akane_portrait.png" alt="Portrait of Akane with a side fringe"></a><br>195M · Akane, <i>Smile Precure</i></td>
    <td width="50%" align="center"><a href="assets/showcase/01_63m_uncond_portrait.png"><img src="assets/showcase/01_63m_uncond_portrait.png" alt="Portrait with hair shaded in rows of dashes"></a><br>63M · No prompt</td>
  </tr>
  <tr>
    <td align="center"><a href="assets/showcase/04_195m_kuma_bear.png"><img src="assets/showcase/04_195m_kuma_bear.png" alt="Kuma the bear beside a Japanese caption"></a><br>195M · Kuma</td>
    <td align="center"><a href="assets/showcase/07_195m_shobon_action.png"><img src="assets/showcase/07_195m_shobon_action.png" alt="Shobon the cat firing a gun"></a><br>195M · Shobon</td>
  </tr>
  <tr>
    <td align="center"><a href="assets/showcase/06_195m_dq6_chibi.png"><img src="assets/showcase/06_195m_dq6_chibi.png" alt="Chibi character with large round eyes"></a><br>195M · <i>Dragon Quest VI</i></td>
    <td align="center"><a href="assets/showcase/08_195m_ff_character.png"><img src="assets/showcase/08_195m_ff_character.png" alt="Character in a tall hat and shaded uniform"></a><br>195M · <i>Final Fantasy</i> job</td>
  </tr>
</table>

[195M gallery · 8 pieces](assets/showcase_195m.png) · [63M gallery · 2 pieces](assets/showcase_63m.png) · [All full-resolution PNGs](assets/showcase/)

```bash
# Run both galleries with the original prompts, seeds and settings
python3 generate_gallery.py --showcase all --out-dir outputs/showcase

# Draw eight new pieces
python3 generate_gallery.py --model 195m --seed 1234 --out-dir outputs/my_gallery
```

Each run saves individual PNGs, a grid and the generated text. The [renderer](src/render.py) uses Saitamaar at 16 px with 18 px line spacing to match MS PGothic proportions.

## How it works

Each piece is a sequence of characters. The model reads a header, a separator and the art itself. Its vocabulary contains 7,120 characters and four special tokens.

- **2D positions.** Each attention head splits its rotary position embeddings (RoPE) evenly between row and column. Two strokes can sit directly above one another even if they’re 80 characters apart in the sequence. The 195M model measures columns using Saitamaar glyph widths. The 63M model assigns each character one or two units.
- **Attention across depth.** `DepthMix` lets each layer learn how to combine earlier blocks’ outputs with the current residual.
- **Document masking.** In 25% of microbatches, the 195M model blocks attention across piece boundaries. In the rest, it can see earlier pieces, often other poses of the same character.
- **Optimization.** Muon updates the hidden weight matrices. AdamW updates the embeddings, output head and normalization parameters.

<details>
<summary>Architecture and training settings</summary>

| Setting | 195M | 63M |
| :--- | :--- | :--- |
| Total parameters | 195.1M | 62.9M |
| Non-embedding parameters | 184.1M | 55.6M |
| Layers / heads | 24 / 12 | 16 / 8 |
| Model / feed-forward width | 768 / 2,048 | 512 / 1,408 |
| Column unit | Saitamaar pixels ÷ 5.5 | East Asian Width (1 or 2) |
| QK normalization | Per head | None |
| Document masking | 25% of microbatches | None |
| Training tokens | 1.51B | 1.44B |
| Peak learning rate | 0.0035 | 0.0030 |
| Final decay | Square root | Linear |

Both models use SwiGLU feed-forward layers, sigmoid attention gates and two layers per `DepthMix` block. See the [model](src/model.py), [optimizer](src/optimizer.py) and [training presets](train.py).

</details>

## Results

| Model | Bits per character | Art-only BPC | Character perplexity |
| :--- | ---: | ---: | ---: |
| [195M](https://huggingface.co/7ucina/yaruo-aa-base/blob/main/yaruo-aa-195m/eval_summary.json) | **1.3187** | **1.3526** | **2.494** |
| [63M](https://huggingface.co/7ucina/yaruo-aa-base/blob/main/yaruo-aa-63m/eval_summary.json) | 1.3946 | 1.4320 | 2.629 |

Lower is better for all three metrics. The art-only score measures bits per character (BPC) without the headers. The linked evaluations cover 512 windows of 2,048 tokens each from held-out source files (1,048,576 tokens total).

**Do pixel widths help?** In a separate ablation, we trained the same 20.9M-parameter model for 16,384,000 tokens per run (seed 42) and evaluated it on 96 validation windows. We varied only how 2D RoPE measures horizontal position.

| Horizontal position | Validation BPC | Art-only BPC |
| :--- | ---: | ---: |
| East Asian Width | 1.8720 | 1.8757 |
| Saitamaar pixels ÷ 8 | 1.8507 | 1.8520 |
| Saitamaar pixels ÷ 5.5 | **1.8407** | **1.8439** |

The 195M model uses the same 5.5 divisor. The gain above was measured at 20.9M parameters. The two released models also differ in size and training setup.

## Training

The [yaruo-mlt-aa dataset](https://huggingface.co/datasets/1anon8anon1/yaruo-mlt-aa) contains **1,381,069 pieces** and 1.66 billion characters. The [preprocessing script](src/data.py) keeps **1,223,470 pieces** with at least two lines and at most 16,384 characters. It holds out about 2% of source files for validation.

Choose one command. On first run, the script downloads and tokenizes the dataset into `data/`. Checkpoints go under `runs/`.

| Command | GPU | Time | Peak VRAM |
| :--- | :--- | ---: | ---: |
| [`./scripts/train_195m.sh`](scripts/train_195m.sh) | 1× H100 SXM5 80 GB | 3.86 h | ~70 GB |
| [`./scripts/train_63m.sh`](scripts/train_63m.sh) | 1× A100 PCIe 80 GB | 3.23 h | ~20 GB |

Both scripts forward extra flags to [train.py](train.py). Training evaluates on 96 windows by default. Add `--val-windows 512` to match the window count in [Results](#results).

To reduce activation memory while keeping the same effective batch size, use gradient checkpointing and accumulate gradients across four microbatches.

```bash
./scripts/train_195m.sh --batch-size 8 --grad-accum 4 --grad-ckpt
```

## Credits and license

- **Code and weights** are released under the [Apache License 2.0](LICENSE).
- **Artwork** was drawn by anonymous 2channel and 5channel artists and collected by the volunteers of やる夫スレ用MLT収集所. The [dataset card](https://huggingface.co/datasets/1anon8anon1/yaruo-mlt-aa#caveats) notes that the art has no explicit license, many pieces depict copyrighted characters, and the collection includes an adult category.
- **[Saitamaar](https://github.com/asciiart-development/SaitamaarFont)** by keage provides the MS PGothic-compatible glyph widths used for rendering and for the 195M model’s horizontal positions.
