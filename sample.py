"""Fast batched KV-cached Shift_JIS AA sampler with HuggingFace auto-download & Saitamaar PNG rendering."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from src.model import (
    SandwichLoopedConfig,
    SandwichLoopedTransformer,
    apply_rope_batched,
    build_char_width_table,
    compute_2d_coords,
    depth_mix_list,
    unit_rms,
)
from src.render import render_card

HF_REPO_ID = "7ucina/yaruo-aa-base"
MODEL_SUBPATHS = {
    "195m": "yaruo-aa-195m/checkpoint.pt",
    "63m": "yaruo-aa-63m/checkpoint.pt",
}


def resolve_checkpoint_and_vocab(
    model_name: str = "195m",
    ckpt_path: str | None = None,
    vocab_path: str | None = None,
    repo_id: str = HF_REPO_ID,
) -> tuple[Path, Path]:
    """Resolve local paths or automatically download from HuggingFace Hub (7ucina/yaruo-aa-base)."""
    from huggingface_hub import hf_hub_download

    if ckpt_path is not None:
        cp = Path(ckpt_path)
    else:
        local_cand = Path("runs") / f"yaruo-aa-{model_name}" / "checkpoint.pt"
        cp = local_cand if local_cand.exists() else Path(hf_hub_download(repo_id=repo_id, filename=MODEL_SUBPATHS[model_name]))

    if vocab_path is not None:
        vp = Path(vocab_path)
    else:
        local_v = Path("data") / "vocab.json"
        vp = local_v if local_v.exists() else Path(hf_hub_download(repo_id=repo_id, filename="vocab.json"))
    return cp, vp


def load_model(
    ckpt_path: Path, vocab_path: Path, device: torch.device
) -> tuple[SandwichLoopedTransformer, dict]:
    vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = SandwichLoopedConfig(**ckpt["config"])
    cw = build_char_width_table(vocab, mode=cfg.rope_mode)
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model = SandwichLoopedTransformer(cfg, char_widths=cw).to(device=device, dtype=dtype)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, vocab


@torch.no_grad()
def generate_batch_kv(
    model: SandwichLoopedTransformer,
    vocab: dict,
    jobs: list[dict],
    max_new_tokens: int = 950,
    device: torch.device = torch.device("cuda:0"),
) -> list[dict]:
    """Decode B independent Shift_JIS AA jobs simultaneously with exact incremental 2D-RoPE KV-cache.

    Each job dict supports:
      - prompt (str | None): header e.g. '2ch/モナー派生/クマー | クマー04（その他派生）' (None => unconditional)
      - seed (int): RNG seed
      - temperature (float): default 1.03
      - min_p (float): default 0.03
      - top_p (float): default 1.0
      - ws_temperature (float | None): optional separate temperature in whitespace margins (margin-aware mode)
      - ws_min_p (float | None): optional separate min_p in whitespace margins
      - max_consec_space (int): default 65
      - max_consec_char (int): default 45
    """
    cfg = model.cfg
    itos = vocab["itos"]
    stoi = {ch: i for i, ch in enumerate(itos)}
    bos_id, eos_id, art_id, pad_id = vocab["bos_id"], vocab["eos_id"], vocab["art_id"], vocab["pad_id"]
    fw_sp, hw_sp = stoi.get("　", -1), stoi.get(" ", -1)

    all_blocks = [*model.blocks_pre, *model.blocks_core, *model.blocks_post]
    n_lay = len(all_blocks)
    B = len(jobs)
    dt = torch.bfloat16 if device.type == "cuda" else torch.float32

    prompt_ids = [
        ([bos_id] + [stoi[c] for c in j["prompt"] if c in stoi] + [art_id]) if j.get("prompt") is not None else [bos_id]
        for j in jobs
    ]
    p_lens = [len(s) for s in prompt_ids]
    max_p = max(p_lens)
    max_total = min(cfg.max_seq_len, max_p + max_new_tokens + 2)
    max_new = max(1, max_total - max_p - 1)
    pad_lens = [max_p - l for l in p_lens]

    k_cache = torch.zeros((n_lay, B, cfg.n_heads, max_total, cfg.head_dim), device=device, dtype=dt)
    v_cache = torch.zeros((n_lay, B, cfg.n_heads, max_total, cfg.head_dim), device=device, dtype=dt)
    valid_k = torch.zeros((B, 1, 1, max_total), device=device, dtype=torch.bool)
    row_cur = torch.zeros((B,), device=device, dtype=torch.int32)
    col_cur = torch.zeros((B,), device=device, dtype=torch.int32)
    prev_tok = torch.zeros((B,), device=device, dtype=torch.long)
    logits = torch.empty((B, cfg.vocab_size), device=device, dtype=torch.float32)

    inv = model.rope_inv_freq_1d.to(torch.float32) if cfg.rope_mode == "1d" else model.rope_inv_freq_2d.to(torch.float32)
    prefill_cache: dict[str, tuple] = {}

    for bi in range(B):
        key = jobs[bi].get("prompt") or "__UNCOND__"
        pl, pad_l = p_lens[bi], pad_lens[bi]
        valid_k[bi, 0, 0, pad_l:max_p] = True
        if key not in prefill_cache:
            idx = torch.tensor([prompt_ids[bi]], dtype=torch.long, device=device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                cur = model.tok_emb_norm(model.tok_emb(idx))
                if cfg.rope_mode == "1d":
                    ang = torch.outer(torch.arange(pl, device=device, dtype=torch.float32), inv)[None, None, :, :]
                    r_last, c_last = 0, 0
                else:
                    r, c = compute_2d_coords(idx, model.char_widths, cfg.nl_id, cfg.bos_id, cfg.eos_id, cfg.art_id)
                    ang = torch.cat(
                        (r.float().unsqueeze(-1) * inv, (c.float() * cfg.rope_col_scale).unsqueeze(-1) * inv), dim=-1
                    ).unsqueeze(1)
                    r_last, c_last = int(r[0, -1].item()), int(c[0, -1].item())
                cos, sin = torch.cos(ang).to(dt), torch.sin(ang).to(dt)
                ks_p, vs_p, stack = [], [], []
                for li, blk in enumerate(all_blocks):
                    qa = blk.get_attn_query(0)
                    u_a = cur if (li == 0 or qa is None) else depth_mix_list(stack, cur, qa, eps=cfg.rms_norm_eps)
                    xn = blk.attn_norm(u_a)
                    q = blk.q_proj(xn).view(1, pl, cfg.n_heads, cfg.head_dim).transpose(1, 2)
                    k = blk.k_proj(xn).view(1, pl, cfg.n_heads, cfg.head_dim).transpose(1, 2)
                    v = blk.v_proj(xn).view(1, pl, cfg.n_heads, cfg.head_dim).transpose(1, 2)
                    if blk.q_norm is not None:
                        q, k = blk.q_norm(q), blk.k_norm(k)
                    q, k = apply_rope_batched(q, cos, sin), apply_rope_batched(k, cos, sin)
                    ks_p.append(k[0])
                    vs_p.append(v[0])
                    y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
                    yf = y.transpose(1, 2).contiguous().view(1, pl, cfg.d_model)
                    if blk.g_proj is not None:
                        yf = yf * torch.sigmoid(blk.g_proj(xn))
                    ao = blk.o_proj(yf)
                    if li % cfg.s_depth == 0:
                        stack.append(unit_rms(cur, eps=cfg.rms_norm_eps))
                        cur = ao
                    else:
                        cur = cur + ao
                    cur = cur + blk.run_ffn(depth_mix_list(stack, cur, blk.get_ffn_query(0), eps=cfg.rms_norm_eps))
                z = model.final_norm(depth_mix_list(stack, cur, model.output_res_query, eps=cfg.rms_norm_eps))
                lg = model.lm_head(z[0, -1, :]).float()
            prefill_cache[key] = (ks_p, vs_p, lg, r_last, c_last, prompt_ids[bi][-1])

        ks_p, vs_p, lg, r_last, c_last, pt_last = prefill_cache[key]
        for li in range(n_lay):
            k_cache[li, bi, :, pad_l:max_p] = ks_p[li]
            v_cache[li, bi, :, pad_l:max_p] = vs_p[li]
        logits[bi] = lg
        row_cur[bi] = r_last
        col_cur[bi] = c_last
        prev_tok[bi] = pt_last

    gens = [torch.Generator(device=device).manual_seed(int(j.get("seed", 42 + i))) for i, j in enumerate(jobs)]
    out_ids = [list(prompt_ids[bi]) for bi in range(B)]
    done = [False] * B
    consec = [(-1, 0) for _ in range(B)]
    consec_ws = [0] * B

    for step in range(max_new):
        if all(done):
            break
        pos = max_p + step
        nxt_list: list[int] = []
        raw_probs = F.softmax(logits, dim=-1)

        for bi in range(B):
            if done[bi]:
                nxt_list.append(eos_id)
                continue
            j = jobs[bi]
            li_vec = logits[bi].clone()
            last_id, run_len = consec[bi]
            max_sp = int(j.get("max_consec_space", 65))
            max_ch = int(j.get("max_consec_char", 45))
            if (last_id in (fw_sp, hw_sp) and run_len >= max_sp) or (
                last_id not in (-1, fw_sp, hw_sp) and run_len >= max_ch
            ):
                li_vec[last_id] = -1e9
            if consec_ws[bi] >= max_sp:
                if fw_sp >= 0:
                    li_vec[fw_sp] = -1e9
                if hw_sp >= 0:
                    li_vec[hw_sp] = -1e9

            temp = float(j.get("temperature", 1.03))
            min_p = float(j.get("min_p", 0.03))
            top_p = float(j.get("top_p", 1.0))
            ws_temp = j.get("ws_temperature")
            ws_min_p = j.get("ws_min_p")
            if ws_temp is not None and fw_sp >= 0 and hw_sp >= 0:
                p_ws = float(raw_probs[bi, fw_sp].item() + raw_probs[bi, hw_sp].item())
                if p_ws > 0.70 and consec_ws[bi] < max_sp:
                    temp = float(ws_temp)
                    if ws_min_p is not None:
                        min_p = float(ws_min_p)

            probs = F.softmax(li_vec / max(1e-5, temp), dim=-1)
            if min_p > 0.0:
                probs = torch.where(probs >= min_p * probs.max(), probs, torch.zeros_like(probs))
            if top_p < 1.0:
                sp, si = torch.sort(probs, descending=True)
                cp = torch.cumsum(sp, dim=-1)
                sp[cp - sp > top_p] = 0.0
                sp = sp / sp.sum().clamp_min(1e-12)
                nxt = int(si[torch.multinomial(sp, 1, generator=gens[bi])].item())
            else:
                probs = probs / probs.sum().clamp_min(1e-12)
                nxt = int(torch.multinomial(probs, 1, generator=gens[bi]).item())

            if nxt == eos_id:
                done[bi] = True
                nxt_list.append(eos_id)
            else:
                out_ids[bi].append(nxt)
                consec[bi] = (nxt, run_len + 1) if nxt == last_id else (nxt, 1)
                consec_ws[bi] = consec_ws[bi] + 1 if nxt in (fw_sp, hw_sp) else 0
                nxt_list.append(nxt)

        if all(done):
            break

        tok = torch.tensor(nxt_list, dtype=torch.long, device=device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            if cfg.rope_mode == "1d":
                ang = (float(pos) * inv)[None, None, None, :]
            else:
                is_bos = tok == cfg.bos_id
                is_ls = (
                    (prev_tok == cfg.nl_id) | (prev_tok == cfg.bos_id) | (prev_tok == cfg.art_id) | (prev_tok == cfg.eos_id) | is_bos
                )
                col_cur = torch.where(is_ls, torch.zeros_like(col_cur), col_cur + model.char_widths[prev_tok])
                row_cur = row_cur + ((prev_tok == cfg.nl_id) | (prev_tok == cfg.art_id)).to(torch.int32) + is_bos.to(torch.int32) * 128
                prev_tok = tok
                ang = torch.cat(
                    (row_cur.float().unsqueeze(-1) * inv, (col_cur.float() * cfg.rope_col_scale).unsqueeze(-1) * inv), dim=-1
                )[:, None, None, :]
            cos, sin = torch.cos(ang).to(dt), torch.sin(ang).to(dt)
            valid_k[:, 0, 0, pos] = True
            attn_m = valid_k[:, :, :, : pos + 1]

            cur = model.tok_emb_norm(model.tok_emb(tok.unsqueeze(1)))
            stack = []
            for li_idx, blk in enumerate(all_blocks):
                qa = blk.get_attn_query(0)
                u_a = cur if (li_idx == 0 or qa is None) else depth_mix_list(stack, cur, qa, eps=cfg.rms_norm_eps)
                xn = blk.attn_norm(u_a)
                q = blk.q_proj(xn).view(B, 1, cfg.n_heads, cfg.head_dim).transpose(1, 2)
                k = blk.k_proj(xn).view(B, 1, cfg.n_heads, cfg.head_dim).transpose(1, 2)
                v = blk.v_proj(xn).view(B, 1, cfg.n_heads, cfg.head_dim).transpose(1, 2)
                if blk.q_norm is not None:
                    q, k = blk.q_norm(q), blk.k_norm(k)
                q, k = apply_rope_batched(q, cos, sin), apply_rope_batched(k, cos, sin)
                k_cache[li_idx, :, :, pos : pos + 1] = k
                v_cache[li_idx, :, :, pos : pos + 1] = v
                y = F.scaled_dot_product_attention(
                    q, k_cache[li_idx, :, :, : pos + 1], v_cache[li_idx, :, :, : pos + 1], attn_mask=attn_m
                )
                yf = y.transpose(1, 2).contiguous().view(B, 1, cfg.d_model)
                if blk.g_proj is not None:
                    yf = yf * torch.sigmoid(blk.g_proj(xn))
                ao = blk.o_proj(yf)
                if li_idx % cfg.s_depth == 0:
                    stack.append(unit_rms(cur, eps=cfg.rms_norm_eps))
                    cur = ao
                else:
                    cur = cur + ao
                cur = cur + blk.run_ffn(depth_mix_list(stack, cur, blk.get_ffn_query(0), eps=cfg.rms_norm_eps))
            z = model.final_norm(depth_mix_list(stack, cur, model.output_res_query, eps=cfg.rms_norm_eps))
            logits = model.lm_head(z[:, 0, :]).float()

    results = []
    for bi in range(B):
        pieces = []
        for tid in out_ids[bi]:
            if tid in (bos_id, eos_id, pad_id):
                continue
            if tid == art_id:
                pieces.append("\n--- ART ---\n")
            elif tid < len(itos):
                pieces.append(itos[tid])
        txt = "".join(pieces)
        hdr, art = txt.split("\n--- ART ---\n", 1) if "\n--- ART ---\n" in txt else ("", txt)
        results.append({
            **jobs[bi],
            "header": hdr.strip(),
            "art": art.rstrip("\n"),
            "text": txt,
            "finished_eos": done[bi],
        })
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description="Sample Shift_JIS AA from yaruo-aa-195m or yaruo-aa-63m.")
    ap.add_argument("--model", choices=["195m", "63m"], default="195m", help="Pretrained model on 7ucina/yaruo-aa-base.")
    ap.add_argument("--ckpt", default=None, help="Optional local checkpoint.pt path (skips HF download).")
    ap.add_argument("--vocab", default=None, help="Optional local vocab.json path (skips HF download).")
    ap.add_argument("--prompt", default=None, help="Header prompt e.g. '2ch/モナー派生/クマー | クマー04（その他派生）' (omit for unconditional).")
    ap.add_argument("--n", type=int, default=1, help="Number of parallel samples.")
    ap.add_argument("--max-tokens", type=int, default=950)
    ap.add_argument("--temperature", type=float, default=1.03, help="1.03 (warm+min_p all-rounder) or 0.97 (calm portraits).")
    ap.add_argument("--min-p", type=float, default=0.03)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--render", default=None, help="Optional Saitamaar PNG output path.")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    cp, vp = resolve_checkpoint_and_vocab(args.model, args.ckpt, args.vocab)
    model, vocab = load_model(cp, vp, device)

    jobs = [
        {"prompt": args.prompt, "temperature": args.temperature, "min_p": args.min_p, "top_p": args.top_p, "seed": args.seed + i}
        for i in range(args.n)
    ]
    t0 = time.perf_counter()
    outs = generate_batch_kv(model, vocab, jobs, max_new_tokens=args.max_tokens, device=device)
    dt = time.perf_counter() - t0

    for i, o in enumerate(outs):
        st = "EOS" if o["finished_eos"] else "MAX"
        print(f"=== Sample {i+1}/{len(outs)} ({args.model}, seed={o['seed']}, {st}, {dt:.1f}s) ===")
        print(o["text"])
        if args.render:
            rp = Path(args.render)
            out_p = rp if len(outs) == 1 else rp.with_stem(f"{rp.stem}_{i+1}")
            card = render_card(o["art"], title=f"{o['header'][:48]} (seed={o['seed']}, {st})", badge=args.model.upper())
            out_p.parent.mkdir(parents=True, exist_ok=True)
            card.save(out_p, optimize=True)
            print(f"[Saved Saitamaar PNG: {out_p}]")


if __name__ == "__main__":
    main()
