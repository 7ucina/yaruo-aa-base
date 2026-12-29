"""Unified trainer for yaruo-aa-195m (H100 v2) and yaruo-aa-63m (A100 v1) on 1anon8anon1/yaruo-mlt-aa."""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src.data import (
    PrefetchBatchLoader,
    build_fixed_val_windows,
    compute_art_token_mask,
    load_memmap,
)
from src.model import (
    SandwichLoopedConfig,
    SandwichLoopedTransformer,
    UnloopedFastForward,
    build_char_width_table,
    make_doc_block_mask,
    verify_model_fp64,
)
from src.optimizer import build_optimizer, get_wsd_lr

PRESETS: dict[str, dict] = {
    "195m": {
        "d_model": 768,
        "n_heads": 12,
        "d_ff": 2048,
        "n_layers": 24,
        "s_depth": 2,
        "rope_mode": "2d_mspgothic",
        "rope_theta": 1000.0,
        "rope_col_scale": 1.0 / 5.5,
        "use_qk_norm": True,
        "doc_mask_prob": 0.25,
        "data_mode": "epoch",
        "wsd_decay": "sqrt",
        "wsd_decay_frac": 0.2,
        "batch_size": 16,
        "grad_accum": 2,
        "seq_len": 2048,
        "steps": 23000,
        "lr": 3.5e-3,
        "warmup_steps": 500,
        "eval_every": 1500,
        "save_every": 3000,
    },
    "63m": {
        "d_model": 512,
        "n_heads": 8,
        "d_ff": 1408,
        "n_layers": 16,
        "s_depth": 2,
        "rope_mode": "2d_eaw",
        "rope_theta": 1000.0,
        "rope_col_scale": 1.0,
        "use_qk_norm": False,
        "doc_mask_prob": 0.0,
        "data_mode": "random",
        "wsd_decay": "linear",
        "wsd_decay_frac": 0.2,
        "batch_size": 16,
        "grad_accum": 1,
        "seq_len": 2048,
        "steps": 44000,
        "lr": 3.0e-3,
        "warmup_steps": 1000,
        "eval_every": 2000,
        "save_every": 4000,
    },
}


@torch.no_grad()
def evaluate(
    model: SandwichLoopedTransformer,
    fast_fwd_raw: UnloopedFastForward,
    val_windows: list[tuple[np.ndarray, np.ndarray]],
    val_art_masks: list[torch.Tensor],
    batch_size: int,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    cfg = model.cfg
    use_amp = device.type == "cuda"
    total_loss = art_loss = 0.0
    total_toks = art_toks = 0

    for s in range(0, len(val_windows), batch_size):
        chunk = val_windows[s : s + batch_size]
        cur_b = len(chunk)
        padded = chunk + [chunk[-1]] * (batch_size - cur_b) if cur_b < batch_size else chunk
        xb = torch.from_numpy(np.stack([c[0] for c in padded])).to(device)
        yb = torch.from_numpy(np.stack([c[1] for c in padded])).to(device)

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            z = fast_fwd_raw(xb)
            logits = model.lm_head(z[:cur_b]).float()

        per_tok = F.cross_entropy(
            logits.reshape(-1, cfg.vocab_size), yb[:cur_b].reshape(-1), reduction="none"
        ).view(cur_b, -1)
        total_loss += per_tok.sum().item()
        total_toks += per_tok.numel()
        am = torch.stack(val_art_masks[s : s + cur_b], dim=0).to(device)
        art_loss += per_tok[am].sum().item()
        art_toks += int(am.sum().item())

    model.train()
    mean_loss = total_loss / max(1, total_toks)
    mean_art = art_loss / max(1, art_toks)
    return {
        "val_loss": mean_loss,
        "val_bpc": mean_loss / math.log(2.0),
        "val_art_loss": mean_art,
        "val_art_bpc": mean_art / math.log(2.0),
    }


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Train yaruo-aa-195m or yaruo-aa-63m on yaruo-mlt-aa.")
    ap.add_argument("--preset", choices=["195m", "63m"], default="195m", help="Base model preset (all flags below override it).")
    ap.add_argument("--name", default=None)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out-dir", default="runs")
    ap.add_argument("--device", default="cuda:0")

    # Optional overrides (None => inherit from --preset)
    ap.add_argument("--d-model", type=int, default=None)
    ap.add_argument("--n-heads", type=int, default=None)
    ap.add_argument("--d-ff", type=int, default=None)
    ap.add_argument("--n-layers", type=int, default=None)
    ap.add_argument("--s-depth", type=int, default=None)
    ap.add_argument("--rope-mode", choices=["2d_mspgothic", "2d_eaw", "2d_char", "1d"], default=None)
    ap.add_argument("--rope-theta", type=float, default=None)
    ap.add_argument("--rope-col-scale", type=float, default=None)
    ap.add_argument("--qk-norm", dest="use_qk_norm", action="store_true", default=None)
    ap.add_argument("--no-qk-norm", dest="use_qk_norm", action="store_false")
    ap.add_argument("--doc-mask-prob", type=float, default=None)
    ap.add_argument("--data-mode", choices=["epoch", "random"], default=None)
    ap.add_argument("--wsd-decay", choices=["linear", "sqrt", "cosine"], default=None)
    ap.add_argument("--wsd-decay-frac", type=float, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--grad-accum", type=int, default=None)
    ap.add_argument("--seq-len", type=int, default=None)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-steps", type=int, default=None)
    ap.add_argument("--eval-every", type=int, default=None)
    ap.add_argument("--save-every", type=int, default=None)
    ap.add_argument("--val-windows", type=int, default=96)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--no-compile", dest="compile", action="store_false")
    ap.add_argument("--skip-verify", action="store_true")
    args = ap.parse_args()

    p = PRESETS[args.preset]
    for k, v in p.items():
        if getattr(args, k) is None:
            setattr(args, k, v)
    if args.name is None:
        args.name = f"yaruo-aa-{args.preset}"
    return args


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.set_float32_matmul_precision("high")

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    use_compile = args.compile and (device.type == "cuda")

    data_dir = Path(args.data_dir)
    vocab = json.loads((data_dir / "vocab.json").read_text(encoding="utf-8"))
    bos_id, eos_id, art_id = int(vocab["bos_id"]), int(vocab["eos_id"]), int(vocab["art_id"])
    nl_id = vocab["itos"].index("\n")

    train_data = load_memmap(data_dir / "train.bin")
    val_data = load_memmap(data_dir / "val.bin")
    char_widths = build_char_width_table(vocab, mode=args.rope_mode)

    cfg = SandwichLoopedConfig(
        vocab_size=int(vocab["vocab_size"]),
        d_model=args.d_model,
        n_heads=args.n_heads,
        d_ff=args.d_ff,
        l_pre=0,
        l_core=args.n_layers,
        l_post=0,
        k_loops=1,
        s_depth=args.s_depth,
        w_local=None,
        w_last=None,
        use_attn_gate=True,
        use_qk_norm=args.use_qk_norm,
        rope_mode=args.rope_mode,
        rope_theta=args.rope_theta,
        rope_col_scale=args.rope_col_scale,
        nl_id=nl_id,
        bos_id=bos_id,
        eos_id=eos_id,
        art_id=art_id,
        max_seq_len=args.seq_len,
    )

    model = SandwichLoopedTransformer(cfg, char_widths=char_widths).to(device)
    if not args.skip_verify:
        verify_model_fp64(model, device)

    opt = build_optimizer(
        model, lr=args.lr, weight_decay=args.weight_decay, compile_ns=use_compile, device_type=device.type
    )
    fast_fwd_raw = UnloopedFastForward(model, use_grad_ckpt=args.grad_ckpt)
    fast_fwd = torch.compile(fast_fwd_raw) if use_compile else fast_fwd_raw

    val_windows = build_fixed_val_windows(val_data, args.seq_len, args.val_windows)
    val_art_masks = [
        compute_art_token_mask(torch.from_numpy(w[0]).unsqueeze(0), bos_id, art_id, eos_id).squeeze(0)
        for w in val_windows
    ]

    toks_per_step = args.batch_size * args.grad_accum * args.seq_len
    total_tokens = toks_per_step * args.steps
    print(
        f"[{args.name}] preset={args.preset} dev={device} | d={cfg.d_model} H={cfg.n_heads} L={cfg.l_eff} "
        f"rope={cfg.rope_mode} qk_norm={cfg.use_qk_norm} dm_p={args.doc_mask_prob} | "
        f"B={args.batch_size}x{args.grad_accum}x{args.seq_len}={toks_per_step:,} tok/step ({total_tokens/1e6:.1f}M tok) | "
        f"lr={args.lr} wsd={args.wsd_decay} | params={opt.param_counts['total_params']/1e6:.2f}M",
        flush=True,
    )

    loader = PrefetchBatchLoader(
        train_data, args.batch_size, args.seq_len, args.seed, device, mode=args.data_mode, prefetch=4
    )
    doc_rng = np.random.default_rng(args.seed + 1337)
    use_amp = device.type == "cuda"
    history: list[dict] = []
    best_val_bpc = float("inf")
    best_state: dict[str, torch.Tensor] | None = None

    out_dir = Path(args.out_dir) / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = t_win = time.perf_counter()
    step_toks = 0
    model.train()

    try:
        for step in range(1, args.steps + 1):
            cur_lr = get_wsd_lr(
                step - 1, args.steps, args.lr, warmup_steps=args.warmup_steps,
                decay_type=args.wsd_decay, decay_frac=args.wsd_decay_frac,
            )
            opt.set_lr(cur_lr)
            opt.zero_grad(set_to_none=True)

            is_eval = (step == 1 or step % args.eval_every == 0 or step == args.steps)
            is_log = (is_eval or step % 100 == 0)
            loss_gpu = torch.zeros((), device=device, dtype=torch.float32)

            for _ in range(args.grad_accum):
                xb, yb = loader.next_batch()
                bm = make_doc_block_mask(xb, bos_id, None) if (args.doc_mask_prob > 0.0 and doc_rng.random() < args.doc_mask_prob) else None
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                    micro_loss = fast_fwd(xb, bm, bm, None, None, yb)
                (micro_loss / args.grad_accum).backward()
                if is_log:
                    loss_gpu = loss_gpu + micro_loss.detach().float() / args.grad_accum

            gnorm_t = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step_toks += toks_per_step

            if is_log:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                now = time.perf_counter()
                tok_s = step_toks / max(1e-6, now - t_win)
                tr_bpc = loss_gpu.item() / math.log(2.0)
                gnorm = gnorm_t.item()

                if is_eval:
                    ev = evaluate(model, fast_fwd_raw, val_windows, val_art_masks, args.batch_size, device)
                    rec = {
                        "step": step,
                        "tokens": step * toks_per_step,
                        "elapsed_s": round(now - t0, 1),
                        "lr": cur_lr,
                        "train_bpc": round(tr_bpc, 4),
                        "grad_norm": round(gnorm, 3),
                        "tok_per_s": round(tok_s, 0),
                        **{k: round(v, 5) for k, v in ev.items()},
                    }
                    history.append(rec)
                    if ev["val_bpc"] < best_val_bpc:
                        best_val_bpc = float(ev["val_bpc"])
                        best_state = {
                            k: (v.detach().to(torch.bfloat16).cpu().clone() if v.is_floating_point() else v.detach().cpu().clone())
                            for k, v in model.state_dict().items()
                        }
                    if args.save_every > 0 and step % args.save_every == 0 and best_state is not None:
                        torch.save({"config": asdict(cfg), "state_dict": best_state, "step": step, "best_val_bpc": best_val_bpc}, out_dir / "checkpoint.pt")
                    print(
                        f"  step {step:5d}/{args.steps} ({now-t0:6.1f}s, {tok_s:6.0f} tok/s) lr={cur_lr:.2e} "
                        f"tr_bpc={tr_bpc:.4f} | val_bpc={ev['val_bpc']:.4f} art_bpc={ev['val_art_bpc']:.4f} gnorm={gnorm:.2f}",
                        flush=True,
                    )
                else:
                    print(
                        f"  step {step:5d}/{args.steps} ({now-t0:6.1f}s, {tok_s:6.0f} tok/s) lr={cur_lr:.2e} "
                        f"tr_bpc={tr_bpc:.4f} gnorm={gnorm:.2f}",
                        flush=True,
                    )
                t_win = time.perf_counter()
                step_toks = 0
    finally:
        loader.stop()

    if best_state is not None:
        torch.save({"config": asdict(cfg), "state_dict": best_state}, out_dir / "checkpoint.pt")
    summary = {
        "name": args.name,
        "preset": args.preset,
        "config": asdict(cfg),
        "params": opt.param_counts,
        "best_val_bpc": round(best_val_bpc, 5),
        "total_tokens": total_tokens,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "history": history,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE {args.name}] best_val_bpc={best_val_bpc:.4f} | saved {out_dir / 'checkpoint.pt'}", flush=True)


if __name__ == "__main__":
    main()
