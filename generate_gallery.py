"""Generate Shift_JIS AA galleries or reproduce the exact curated showcase for 195M and 63M models."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from sample import generate_batch_kv, load_model, resolve_checkpoint_and_vocab
from src.render import render_card, render_grid

# Exact curated showcase recipes (prompts, seeds, and decoding settings)
SHOWCASE_195M: list[dict] = [
    {
        "filename": "01_195m_yukkuri_duo.png",
        "title": 'Yukkuri Reimu & Marisa — "Take it easy!!!"',
        "prompt": "2ch/元ネタ有り/ゆっくり/ゆっくりその他 | ゆっくり：博麗霊夢と霧雨魔理沙1",
        "temperature": 1.03, "min_p": 0.03, "seed": 8001,
    },
    {
        "filename": "02_195m_akane_portrait.png",
        "title": "Anime Portrait — Smile Precure Akane",
        "prompt": "は行/ふ/プリキュア/07スマイルプリキュア/日野あかね | 日野あかね02（別衣装）",
        "temperature": 0.97, "min_p": 0.018, "seed": 8103,
    },
    {
        "filename": "03_195m_yaranaio.png",
        "title": "Classic Yaranaio — Suit & Tie",
        "prompt": "2ch/やる夫派生/やらない夫 | やらない夫07（コスプレその２）",
        "temperature": 1.03, "min_p": 0.03, "seed": 8009,
    },
    {
        "filename": "04_195m_kuma_bear.png",
        "title": "Kuma Bear + Japanese Caption",
        "prompt": "2ch/モナー派生/クマー | クマー04（その他派生）",
        "temperature": 1.03, "min_p": 0.03, "seed": 8000,
    },
    {
        "filename": "05_195m_trpg_comic.png",
        "title": "TRPG Comic Panel + Speech Bubble",
        "prompt": "2ch/元ネタ有り/ゆっくり/ゆっくりその他 | ゆっくり：博麗霊夢と霧雨魔理沙1",
        "temperature": 0.82, "min_p": 0.04, "ws_temperature": 0.98, "ws_min_p": 0.01, "max_consec_space": 70, "max_consec_char": 999, "seed": 3004,
    },
    {
        "filename": "06_195m_dq6_chibi.png",
        "title": "Chibi Character — Dragon Quest VI",
        "prompt": "A・0・記号/D/Dragon Quest | VI",
        "temperature": 1.03, "min_p": 0.03, "seed": 8007,
    },
    {
        "filename": "07_195m_shobon_action.png",
        "title": "Shobon Action Cat",
        "prompt": "2ch/ショボーン派生 | ショボーン",
        "temperature": 1.03, "min_p": 0.03, "seed": 8008,
    },
    {
        "filename": "08_195m_ff_character.png",
        "title": "Uniformed Character Portrait — FF Job",
        "prompt": "A・0・記号/F/FINAL FANTASY | ジョブ",
        "temperature": 1.03, "min_p": 0.03, "seed": 8004,
    },
]

SHOWCASE_63M: list[dict] = [
    {
        "filename": "01_63m_uncond_portrait.png",
        "title": "Unconditional Portrait (0/23 lines in train)",
        "prompt": None,
        "temperature": 1.00, "min_p": 0.0, "top_p": 0.99, "max_consec_space": 999, "max_consec_char": 999, "max_new_tokens": 1100, "seed": 1016,
    },
    {
        "filename": "02_63m_yukkuri_2frame.png",
        "title": "2-Frame Yukkuri Comic + Speech Bubbles",
        "prompt": "2ch/元ネタ有り/ゆっくり/紅魔郷 | ゆっくり：パチュリー・ノーレッジ2",
        "temperature": 1.03, "min_p": 0.03, "seed": 7002,
    },
]

DEFAULT_PROMPTS: list[tuple[str, str | None]] = [
    ("Kuma Bear", "2ch/モナー派生/クマー | クマー04（その他派生）"),
    ("Yukkuri Reimu & Marisa", "2ch/元ネタ有り/ゆっくり/ゆっくりその他 | ゆっくり：博麗霊夢と霧雨魔理沙1"),
    ("Yukkuri Patchouli", "2ch/元ネタ有り/ゆっくり/紅魔郷 | ゆっくり：パチュリー・ノーレッジ2"),
    ("Smile Precure Akane", "は行/ふ/プリキュア/07スマイルプリキュア/日野あかね | 日野あかね02（別衣装）"),
    ("Final Fantasy Job", "A・0・記号/F/FINAL FANTASY | ジョブ"),
    ("Dragon Quest VI", "A・0・記号/D/Dragon Quest | VI"),
    ("Yaranaio", "2ch/やる夫派生/やらない夫 | やらない夫07（コスプレその２）"),
    ("Shobon", "2ch/ショボーン派生 | ショボーン"),
]


def run_gallery(
    model_name: str,
    jobs: list[dict],
    out_dir: Path,
    grid_name: str,
    cols: int,
    heading: str,
    subheading: str,
    ckpt: str | None,
    vocab: str | None,
    device: torch.device,
) -> None:
    cp, vp = resolve_checkpoint_and_vocab(model_name, ckpt, vocab)
    model, voc = load_model(cp, vp, device)
    max_new = max(int(j.get("max_new_tokens", 950)) for j in jobs)

    t0 = time.perf_counter()
    outs = generate_batch_kv(model, voc, jobs, max_new_tokens=max_new, device=device)
    print(f"[{model_name}] Generated {len(outs)} pieces in {time.perf_counter()-t0:.1f}s (EOS={sum(o['finished_eos'] for o in outs)}/{len(outs)})", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    ind_dir = out_dir / f"cards_{model_name}"
    ind_dir.mkdir(parents=True, exist_ok=True)

    is_195 = model_name == "195m"
    badge = "195M H100 v2" if is_195 else "63M A100 v1"
    badge_col = (29, 78, 216) if is_195 else (109, 40, 217)
    bar_bg = (238, 243, 252) if is_195 else (243, 240, 250)

    cards = []
    raw_txt = []
    for i, o in enumerate(outs, 1):
        st = "EOS" if o["finished_eos"] else "MAX"
        ttl = f"{o.get('title') or o['header'][:42]} ({st})"
        card = render_card(o["art"], title=ttl, badge=badge, badge_color=badge_col, bar_bg=bar_bg)
        fname = o.get("filename") or f"{i:02d}_{model_name}_seed{o['seed']}.png"
        card.save(ind_dir / fname, optimize=True)
        cards.append(card)
        raw_txt.append(f"=== {ttl} | seed={o['seed']} ===\n{o['text']}\n")

    sheet = render_grid(cards, cols=cols, heading=heading, subheading=subheading)
    sheet_path = out_dir / grid_name
    sheet.save(sheet_path, optimize=True)
    (out_dir / f"gallery_{model_name}.txt").write_text("\n".join(raw_txt), encoding="utf-8")
    print(f"Saved gallery grid: {sheet_path} ({sheet.size[0]}x{sheet.size[1]})", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate Shift_JIS AA galleries or reproduce the curated showcase.")
    ap.add_argument("--showcase", choices=["195m", "63m", "all"], default=None, help="Reproduce the exact curated showcase gallery.")
    ap.add_argument("--model", choices=["195m", "63m"], default="195m", help="Model for custom gallery mode.")
    ap.add_argument("--ckpt", default=None, help="Optional local checkpoint.pt path (for single-model runs).")
    ap.add_argument("--ckpt-195m", default=None, help="Optional local 195m checkpoint.pt path.")
    ap.add_argument("--ckpt-63m", default=None, help="Optional local 63m checkpoint.pt path.")
    ap.add_argument("--vocab", default=None, help="Optional local vocab.json path.")
    ap.add_argument("--out-dir", default="outputs/gallery")
    ap.add_argument("--temperature", type=float, default=1.03)
    ap.add_argument("--min-p", type=float, default=0.03)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cols", type=int, default=4)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)

    if args.showcase is not None:
        if args.showcase in ("195m", "all"):
            run_gallery(
                "195m", SHOWCASE_195M, out_dir, "showcase_195m.png", cols=4,
                heading="yaruo-aa-195m Showcase — H100 v2 (195M, 1.319 BPC, 2d_mspgothic + QK-Norm)",
                subheading="8 curated Shift_JIS AA generations rendered in authentic Saitamaar (MS PGothic 16px / 18px) proportions",
                ckpt=args.ckpt_195m or (args.ckpt if args.showcase == "195m" else None),
                vocab=args.vocab, device=device,
            )
        if args.showcase in ("63m", "all"):
            run_gallery(
                "63m", SHOWCASE_63M, out_dir, "showcase_63m.png", cols=2,
                heading="yaruo-aa-63m Showcase — A100 v1 (63M, 1.395 BPC, 2d_eaw)",
                subheading="2 curated Shift_JIS AA generations (including unconditional 0/23 train-line-overlap portrait)",
                ckpt=args.ckpt_63m or (args.ckpt if args.showcase == "63m" else None),
                vocab=args.vocab, device=device,
            )
        return

    jobs = [
        {"title": lbl, "prompt": hdr, "temperature": args.temperature, "min_p": args.min_p, "seed": args.seed + i}
        for i, (lbl, hdr) in enumerate(DEFAULT_PROMPTS)
    ]
    run_gallery(
        args.model, jobs, out_dir, f"gallery_{args.model}.png", cols=args.cols,
        heading=f"yaruo-aa-{args.model} Gallery (T={args.temperature}, min_p={args.min_p}, seed={args.seed})",
        subheading="Rendered in authentic Saitamaar (MS PGothic 16px / 18px) proportions",
        ckpt=args.ckpt, vocab=args.vocab, device=device,
    )


if __name__ == "__main__":
    main()
