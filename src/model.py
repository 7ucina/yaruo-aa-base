"""Non-Recurrent Dense Sandwich Looped Transformer with 2D RoPE (Third Arch from ~/ML/persistence).

Implements BRL_SWA_SPEC.md adapted for ASCII/Shift_JIS art without block recurrence (full-sequence
parallel causal execution; Dense SwiGLU; 2D (row, col) RoPE for spatial image understanding):
  - Stage 1: Unlooped Prelude (L_pre layers, K=1)
  - Stage 2: Weight-Shared Looped Core (L_core physical layers x K loops; K=1 recovers unlooped baseline)
  - Stage 3: Unlooped Coda (L_post layers, K=1) + Output DepthMix + final_norm + untied lm_head
  - Depthwise Block Attention Residuals (`DepthMix`):
      Every Attention (j > 0), FFN (j >= 0), and final readout attends over completed unit-RMS depth
      blocks (with b_0 = UnitRMS(tok_emb_norm(tok_emb)) permanently at slot 0) + live partial residual c.
  - Elementwise Sigmoid Attention Output Gate (`g_proj`) before `o_proj`
  - 2D RoPE (`2d_eaw` visual-width columns, `2d_char` char-index columns, or `1d` ablation):
      Splits each head's channels evenly between vertical line coordinate `row` and horizontal column
      coordinate `col`, computed strictly causally from token IDs on GPU with zero Python loops.
  - Two-Window Depth-Block Attention Schedule (`w_local`, `w_last`):
      Fast compiled FlexAttention for sliding windows, FlashAttention SDPA when w is None or w >= T.
"""

from __future__ import annotations

import math
import unicodedata
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention.flex_attention import BlockMask, create_block_mask, flex_attention
from torch.utils.checkpoint import checkpoint as grad_checkpoint


def compute_swiglu_dff(d_model: int) -> int:
    """SwiGLU hidden width: round_up(8/3 * d_model, 128 if d_model > 512 else 64)."""
    multiple = 128 if d_model > 512 else 64
    raw = math.ceil((8 * d_model) / 3)
    return ((raw + multiple - 1) // multiple) * multiple


def build_char_width_table(
    vocab: dict, mode: str = "2d_eaw", font_path: str | None = None
) -> torch.Tensor:
    """Build (vocab_size,) int32 per-token horizontal advance width table for 2D RoPE.

    Special framing tokens (<PAD>, <BOS>, <EOS>, <ART>) and newline '\\n' have width 0.
    - '2d_eaw': East-Asian Wide/Fullwidth/Ambiguous chars have width 2, halfwidth/ASCII have width 1.
    - '2d_mspgothic': exact MS PGothic / Saitamaar 16px horizontal advance width in integer pixels.
    - '2d_char': all printable chars have width 1.
    """
    vocab_size = int(vocab["vocab_size"])
    itos = vocab["itos"]
    special_ids = {int(vocab["pad_id"]), int(vocab["bos_id"]), int(vocab["eos_id"]), int(vocab["art_id"])}
    widths = torch.ones(vocab_size, dtype=torch.int32)
    font = None
    if mode == "2d_mspgothic":
        from pathlib import Path
        from PIL import ImageFont
        if font_path is None:
            here = Path(__file__).resolve().parent
            cand = here.parent / "fonts" / "Saitamaar.ttf"
            fp = str(cand if cand.exists() else here / "fonts" / "Saitamaar.ttf")
        else:
            fp = font_path
        font = ImageFont.truetype(fp, 16)
    for sid in special_ids:
        widths[sid] = 0
    for i, ch in enumerate(itos):
        if i in special_ids:
            widths[i] = 0
            continue
        if ch == "\n" or ch == "\r":
            widths[i] = 0
        elif mode == "2d_mspgothic":
            widths[i] = max(1, int(round(font.getlength(ch))))
        elif mode == "2d_eaw":
            eaw = unicodedata.east_asian_width(ch)
            widths[i] = 2 if eaw in ("F", "W", "A") else 1
        else:
            widths[i] = 1
    return widths


def compute_2d_coords(
    idx: torch.Tensor,
    char_widths: torch.Tensor,
    nl_id: int,
    bos_id: int,
    eos_id: int,
    art_id: int,
    doc_row_jump: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute strictly causal 2D coordinates (row, col) of shape (B, T) on GPU.

    At position t:
      - `col[t]` is the cumulative horizontal width since the start of the current line (tokens 0..t-1).
        Resets to 0 immediately after `\\n`, `<BOS>`, `<ART>`, `<EOS>`, or at `<BOS>`.
      - `row[t]` increments by +1 immediately after `\\n` or `<ART>`, and jumps by `+doc_row_jump`
        at `<BOS>` (for t > 0) so packed art pieces never collide in 2D relative coordinates.
    Strictly causal: `(row[t], col[t])` depends ONLY on `idx[:, :t]` and `(idx[:, t] == bos_id)`.
    """
    b, t = idx.shape
    device = idx.device

    # Shifted previous tokens (position 0 has no previous token)
    prev = torch.empty_like(idx)
    prev[:, 0] = bos_id
    prev[:, 1:] = idx[:, :-1]

    # Horizontal advance before position t comes from token t-1 (0 at t=0)
    w_prev = char_widths[prev]
    w_prev[:, 0] = 0
    cum_w = torch.cumsum(w_prev, dim=1)

    is_bos = idx == bos_id
    is_line_start = (
        (prev == nl_id)
        | (prev == bos_id)
        | (prev == art_id)
        | (prev == eos_id)
        | is_bos
    )
    is_line_start[:, 0] = True

    reset_vals = torch.where(is_line_start, cum_w, torch.zeros_like(cum_w))
    line_base = torch.cummax(reset_vals, dim=1).values
    col = cum_w - line_base

    # Row increments: +1 after \n or <ART>; +doc_row_jump when a new <BOS> starts (t > 0)
    row_inc = ((prev == nl_id) | (prev == art_id)).to(torch.int32)
    row_inc[:, 0] = 0
    bos_jump = is_bos.to(torch.int32) * doc_row_jump
    bos_jump[:, 0] = 0
    row = torch.cumsum(row_inc + bos_jump, dim=1)
    return row, col


def unit_rms(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Parameter-free unit RMS normalization (native fused F.rms_norm in bf16/fp32; exact FP64 path)."""
    if x.dtype != torch.float64:
        return F.rms_norm(x, (x.size(-1),), None, eps)
    inv_rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    return x * inv_rms


class RMSNorm(nn.Module):
    """Pre-RMSNorm with native fused F.rms_norm in bf16/fp32, exact FP64 path, and no bias."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dtype != torch.float64:
            return F.rms_norm(x, (x.size(-1),), self.weight.to(x.dtype), self.eps)
        inv_rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x * inv_rms) * self.weight


def apply_rope_batched(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply 1D or 2D RoPE to x (B, H, T, D) using cos/sin of shape (B_or_1, 1, T, D//2)."""
    if x.dtype == torch.float64:
        cos_t, sin_t, xa = cos.to(torch.float64), sin.to(torch.float64), x
    else:
        cos_t, sin_t, xa = cos.to(x.dtype), sin.to(x.dtype), x
    x1, x2 = xa[..., ::2], xa[..., 1::2]
    out1 = x1 * cos_t - x2 * sin_t
    out2 = x1 * sin_t + x2 * cos_t
    return torch.stack((out1, out2), dim=-1).flatten(-2)


def depth_mix_list(
    stack: list[torch.Tensor],
    cur: torch.Tensor,
    query: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Zero-copy Block AttnRes (DepthMix) over exact list of R committed unit-RMS blocks + live cur."""
    dt = cur.dtype
    c_hat = unit_rms(cur, eps=eps)
    acc_dtype = torch.float64 if dt == torch.float64 else torch.float32
    scale = cur.size(-1) ** -0.5
    q_dt = query.to(dt)
    src = torch.stack((*stack, c_hat), dim=0)  # (R + 1, B, T, D)
    scores = torch.matmul(src, q_dt).to(acc_dtype) * scale  # (R + 1, B, T)
    weights = F.softmax(scores, dim=0).to(dt)
    return (weights.unsqueeze(-1) * src).sum(dim=0)


class UnloopedFastForward(nn.Module):
    """Compiled full-network fast path for ANY unlooped (k_loops=1) model without buffer copies.

    Optionally fuses `lm_head + F.cross_entropy` inside the compiled graph when `targets` is passed,
    avoiding an uncompiled FP32 (B*T, V) logit copy.
    """

    def __init__(self, model: SandwichLoopedTransformer, use_grad_ckpt: bool = False) -> None:
        super().__init__()
        self.model = model
        self.use_grad_ckpt = use_grad_ckpt

    def _all_blocks(self) -> list[SandwichLayer]:
        return [*self.model.blocks_pre, *self.model.blocks_core, *self.model.blocks_post]

    def forward(
        self,
        idx: torch.Tensor,
        bm_local: BlockMask | None = None,
        bm_last: BlockMask | None = None,
        dm_local: torch.Tensor | None = None,
        dm_last: torch.Tensor | None = None,
        targets: torch.Tensor | None = None,
    ) -> torch.Tensor:
        cfg = self.model.cfg
        cur = self.model.tok_emb_norm(self.model.tok_emb(idx))
        acc_dtype = torch.float64 if cur.dtype == torch.float64 else torch.float32
        cos, sin = self.model.compute_rope_cos_sin(idx, acc_dtype=acc_dtype)
        stack: list[torch.Tensor] = []

        for li, blk in enumerate(self._all_blocks()):
            is_last = (li % cfg.s_depth) == (cfg.s_depth - 1)
            w = cfg.w_last if is_last else cfg.w_local
            bm = bm_last if is_last else bm_local
            dm = dm_last if is_last else dm_local

            qa = blk.get_attn_query(0)
            u_attn = cur if (li == 0 or qa is None) else depth_mix_list(stack, cur, qa, eps=cfg.rms_norm_eps)
            if self.use_grad_ckpt and self.training:
                attn_out = grad_checkpoint(blk.run_attention, u_attn, cos, sin, bm, dm, w, use_reentrant=False)
            else:
                attn_out = blk.run_attention(u_attn, cos, sin, bm, dm, w)

            if li % cfg.s_depth == 0:
                stack.append(unit_rms(cur, eps=cfg.rms_norm_eps))
                cur = attn_out
            else:
                cur = cur + attn_out

            qf = blk.get_ffn_query(0)
            u_ffn = depth_mix_list(stack, cur, qf, eps=cfg.rms_norm_eps)
            if self.use_grad_ckpt and self.training:
                cur = cur + grad_checkpoint(blk.run_ffn, u_ffn, use_reentrant=False)
            else:
                cur = cur + blk.run_ffn(u_ffn)

        h_mixed = depth_mix_list(stack, cur, self.model.output_res_query, eps=cfg.rms_norm_eps)
        z = self.model.final_norm(h_mixed)
        if targets is not None:
            logits = self.model.lm_head(z)
            return F.cross_entropy(logits.reshape(-1, cfg.vocab_size), targets.reshape(-1))
        return z


def depth_mix_masked(
    stack_buf: torch.Tensor,
    valid_mask: torch.Tensor,
    cur: torch.Tensor,
    query: torch.Tensor,
    eps: float = 1e-6,
    return_weights: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Static-shape Block AttnRes (DepthMix) over valid slots in stack_buf + live partial cur."""
    dt = cur.dtype
    c_hat = unit_rms(cur, eps=eps)
    acc_dtype = torch.float64 if dt == torch.float64 else torch.float32
    scale = cur.size(-1) ** -0.5

    q_dt = query.to(dt)
    s_stack = torch.matmul(stack_buf, q_dt).to(acc_dtype) * scale  # (R_max, B, T)
    s_stack = s_stack.masked_fill(~valid_mask[:, None, None], float("-inf"))
    s_cur = (torch.matmul(c_hat, q_dt).to(acc_dtype) * scale).unsqueeze(0)  # (1, B, T)

    weights = F.softmax(torch.cat((s_stack, s_cur), dim=0), dim=0)  # (R_max + 1, B, T)
    w_dt = weights.to(dt)
    mixed = (w_dt[:-1].unsqueeze(-1) * stack_buf).sum(dim=0) + w_dt[-1].unsqueeze(-1) * c_hat
    if return_weights:
        return mixed, weights.permute(1, 2, 0).float()
    return mixed


def make_swa_block_mask(seq_len: int, window_size: int, device: torch.device) -> BlockMask:
    """Create FlexAttention BlockMask for causal sliding window 0 <= q - k < window_size."""
    def mask_mod(b, h, q_idx, kv_idx):
        return (q_idx >= kv_idx) & (q_idx - kv_idx < window_size)
    return create_block_mask(mask_mod, B=None, H=None, Q_LEN=seq_len, KV_LEN=seq_len, device=device)


def make_dense_swa_mask(seq_len: int, window_size: int | None, device: torch.device) -> torch.Tensor:
    """Boolean causal SWA mask (1, 1, T, T) for exact FP64 verification and autoregressive sampling."""
    idx = torch.arange(seq_len, device=device)
    diff = idx.unsqueeze(1) - idx.unsqueeze(0)
    if window_size is None or window_size >= seq_len:
        return (diff >= 0).unsqueeze(0).unsqueeze(0)
    return ((diff >= 0) & (diff < window_size)).unsqueeze(0).unsqueeze(0)


def make_doc_block_mask(
    idx: torch.Tensor, bos_id: int, window_size: int | None = None
) -> BlockMask:
    """Build per-batch FlexAttention BlockMask enforcing causal + document (<BOS>) boundaries (+ optional SWA)."""
    b, t = idx.shape
    doc_id = (idx == bos_id).to(torch.int32).cumsum(dim=1)

    if window_size is None or window_size >= t:
        def mask_mod(bi, h, q_idx, kv_idx):
            return (q_idx >= kv_idx) & (doc_id[bi, q_idx] == doc_id[bi, kv_idx])
    else:
        w = int(window_size)
        def mask_mod(bi, h, q_idx, kv_idx):
            return (q_idx >= kv_idx) & ((q_idx - kv_idx) < w) & (doc_id[bi, q_idx] == doc_id[bi, kv_idx])

    return create_block_mask(mask_mod, B=b, H=None, Q_LEN=t, KV_LEN=t, device=idx.device)


@dataclass
class SandwichLoopedConfig:
    vocab_size: int
    d_model: int = 384
    n_heads: int = 6
    d_ff: int | None = None
    l_pre: int = 2
    l_core: int = 4
    l_post: int = 2
    k_loops: int = 2
    s_depth: int = 2
    w_local: int | None = 128          # None => full causal attention
    w_last: int | None = 512           # None => full causal attention
    use_attn_gate: bool = True
    use_qk_norm: bool = False
    per_loop_queries: bool = False
    rope_mode: str = "2d_eaw"          # "2d_eaw", "2d_mspgothic", "2d_char", or "1d"
    rope_theta: float = 1000.0         # 1000.0 ideal for 2D (row, col); 10000.0 for 1D
    rope_col_scale: float = 1.0        # scale applied to col before inv_freq (e.g. 1/5.5 for 2d_mspgothic)
    nl_id: int = 10
    bos_id: int = 1
    eos_id: int = 2
    art_id: int = 3
    deep_supervision: str = "final_only"  # "final_only", "full_coda", "direct_aux"
    aux_loss_weight: float = 0.25
    max_seq_len: int = 2048
    rms_norm_eps: float = 1e-6

    def __post_init__(self) -> None:
        if self.d_ff is None:
            self.d_ff = compute_swiglu_dff(self.d_model)
        assert self.d_model % self.n_heads == 0
        head_dim = self.d_model // self.n_heads
        assert head_dim % 4 == 0, f"head_dim ({head_dim}) must be divisible by 4 for 2D RoPE"
        assert self.k_loops >= 1
        assert self.l_pre % self.s_depth == 0, "l_pre must be divisible by s_depth"
        assert self.l_core % self.s_depth == 0, "l_core must be divisible by s_depth"
        assert self.l_post % self.s_depth == 0, "l_post must be divisible by s_depth"
        assert self.rope_mode in ("2d_eaw", "2d_mspgothic", "2d_char", "1d")
        assert self.deep_supervision in ("final_only", "full_coda", "direct_aux")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def l_phys(self) -> int:
        return self.l_pre + self.l_core + self.l_post

    @property
    def l_eff(self) -> int:
        return self.l_pre + self.k_loops * self.l_core + self.l_post

    @property
    def r_max(self) -> int:
        return self.l_eff // self.s_depth


class SwiGLU(nn.Module):
    """Bias-free SwiGLU MLP with separate w_gate, w_up, w_down projections."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class SandwichLayer(nn.Module):
    """Pre-RMSNorm Gated Causal Attention (2D RoPE) + Dense SwiGLU + Block AttnRes queries."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        eps: float = 1e-6,
        has_attn_res: bool = True,
        use_attn_gate: bool = True,
        use_qk_norm: bool = False,
        n_query_slots: int = 1,
    ) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.eps = eps
        self.n_query_slots = n_query_slots

        if has_attn_res:
            shape = (n_query_slots, d_model) if n_query_slots > 1 else (d_model,)
            self.attn_res_query = nn.Parameter(torch.zeros(shape))
        else:
            self.attn_res_query = None
        q_shape = (n_query_slots, d_model) if n_query_slots > 1 else (d_model,)
        self.ffn_res_query = nn.Parameter(torch.zeros(q_shape))

        self.attn_norm = RMSNorm(d_model, eps=eps)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim, eps=eps) if use_qk_norm else None
        self.k_norm = RMSNorm(self.head_dim, eps=eps) if use_qk_norm else None
        self.g_proj = nn.Linear(d_model, d_model, bias=False) if use_attn_gate else None
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        self.mlp_norm = RMSNorm(d_model, eps=eps)
        self.mlp = SwiGLU(d_model, d_ff)

    def get_attn_query(self, loop_idx: int = 0) -> torch.Tensor | None:
        if self.attn_res_query is None:
            return None
        return self.attn_res_query[loop_idx] if self.n_query_slots > 1 else self.attn_res_query

    def get_ffn_query(self, loop_idx: int = 0) -> torch.Tensor:
        return self.ffn_res_query[loop_idx] if self.n_query_slots > 1 else self.ffn_res_query

    def run_attention(
        self,
        u_attn: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        block_mask: BlockMask | None,
        dense_mask: torch.Tensor | None,
        window_size: int | None,
    ) -> torch.Tensor:
        b, t, c = u_attn.shape
        xn = self.attn_norm(u_attn)
        q = self.q_proj(xn).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(xn).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(xn).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        if self.q_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)
        q = apply_rope_batched(q, cos, sin)
        k = apply_rope_batched(k, cos, sin)

        if u_attn.dtype == torch.float64:
            if dense_mask is None:
                y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            else:
                y = F.scaled_dot_product_attention(q, k, v, attn_mask=dense_mask[:, :, :t, :t])
        elif block_mask is not None:
            y = flex_attention(q, k, v, block_mask=block_mask)
        elif window_size is None or window_size >= t:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            assert dense_mask is not None
            y = F.scaled_dot_product_attention(
                q.float(), k.float(), v.float(), attn_mask=dense_mask[:, :, :t, :t]
            ).to(u_attn.dtype)

        y_flat = y.transpose(1, 2).contiguous().view(b, t, c)
        if self.g_proj is not None:
            g = torch.sigmoid(self.g_proj(xn))
            y_flat = y_flat * g
        return self.o_proj(y_flat)

    def run_ffn(self, u_ffn: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.mlp_norm(u_ffn))


class StagePass(nn.Module):
    """Modular compiled stage pass (Prelude, 1 Core Loop, or Coda) over fixed-capacity stack_buf."""

    def __init__(
        self,
        blocks: nn.ModuleList,
        s_depth: int,
        w_local: int | None,
        w_last: int | None,
        eps: float,
        is_first_stage: bool = False,
        use_grad_ckpt: bool = False,
    ) -> None:
        super().__init__()
        self.blocks = blocks
        self.s_depth = s_depth
        self.w_local = w_local
        self.w_last = w_last
        self.eps = eps
        self.is_first_stage = is_first_stage
        self.use_grad_ckpt = use_grad_ckpt

    def _run_layer(
        self,
        li: int,
        blk: SandwichLayer,
        stack_buf: torch.Tensor,
        valid_mask: torch.Tensor,
        cur: torch.Tensor,
        slot: torch.Tensor | None,
        cos: torch.Tensor,
        sin: torch.Tensor,
        bm: BlockMask | None,
        dm: torch.Tensor | None,
        w: int | None,
        loop_idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        qa = blk.get_attn_query(loop_idx)
        if (self.is_first_stage and li == 0) or qa is None:
            u_attn = cur
        else:
            u_attn = depth_mix_masked(stack_buf, valid_mask, cur, qa, eps=self.eps)

        attn_out = blk.run_attention(u_attn, cos, sin, bm, dm, w)

        if slot is not None:
            b_new = unit_rms(cur, eps=self.eps).unsqueeze(0)
            stack_buf = torch.where(slot[:, None, None, None], b_new, stack_buf)
            valid_mask = valid_mask | slot
            cur = attn_out
        else:
            cur = cur + attn_out

        qf = blk.get_ffn_query(loop_idx)
        u_ffn = depth_mix_masked(stack_buf, valid_mask, cur, qf, eps=self.eps)
        cur = cur + blk.run_ffn(u_ffn)
        return stack_buf, valid_mask, cur

    def forward(
        self,
        stack_buf: torch.Tensor,
        valid_mask: torch.Tensor,
        cur: torch.Tensor,
        commit_masks: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        bm_local: BlockMask | None,
        bm_last: BlockMask | None,
        dm_local: torch.Tensor | None,
        dm_last: torch.Tensor | None,
        loop_idx: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        commit_idx = 0
        for li, blk in enumerate(self.blocks):
            is_last_in_depth_blk = (li % self.s_depth) == (self.s_depth - 1)
            w = self.w_last if is_last_in_depth_blk else self.w_local
            bm = bm_last if is_last_in_depth_blk else bm_local
            dm = dm_last if is_last_in_depth_blk else dm_local

            if li % self.s_depth == 0:
                slot = commit_masks[commit_idx]
                commit_idx += 1
            else:
                slot = None

            if self.use_grad_ckpt and self.training:
                def _fn(sb, vm, c, sl, co, si, _li=li, _blk=blk, _bm=bm, _dm=dm, _w=w, _lp=loop_idx):
                    return self._run_layer(_li, _blk, sb, vm, c, sl, co, si, _bm, _dm, _w, _lp)
                stack_buf, valid_mask, cur = grad_checkpoint(
                    _fn, stack_buf, valid_mask, cur, slot, cos, sin, use_reentrant=False
                )
            else:
                stack_buf, valid_mask, cur = self._run_layer(
                    li, blk, stack_buf, valid_mask, cur, slot, cos, sin, bm, dm, w, loop_idx
                )

        return stack_buf, valid_mask, cur


class OutputReadout(nn.Module):
    """Output DepthMix + final_norm."""

    def __init__(self, model: SandwichLoopedTransformer) -> None:
        super().__init__()
        self.model = model

    def forward(self, stack_buf: torch.Tensor, valid_mask: torch.Tensor, cur: torch.Tensor) -> torch.Tensor:
        h_mixed = depth_mix_masked(
            stack_buf, valid_mask, cur, self.model.output_res_query, eps=self.model.cfg.rms_norm_eps
        )
        return self.model.final_norm(h_mixed)


class SandwichLoopedTransformer(nn.Module):
    """Non-Recurrent Dense BRL-SWA with 2D RoPE: Prelude -> Looped Core (K) -> Coda + Block AttnRes + Attn Gate."""

    def __init__(self, cfg: SandwichLoopedConfig, char_widths: torch.Tensor | None = None) -> None:
        super().__init__()
        self.cfg = cfg
        assert cfg.d_ff is not None

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.tok_emb_norm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)

        def make_layer(has_attn_res: bool, n_q: int = 1) -> SandwichLayer:
            return SandwichLayer(
                d_model=cfg.d_model,
                n_heads=cfg.n_heads,
                d_ff=cfg.d_ff,
                eps=cfg.rms_norm_eps,
                has_attn_res=has_attn_res,
                use_attn_gate=cfg.use_attn_gate,
                use_qk_norm=cfg.use_qk_norm,
                n_query_slots=n_q,
            )

        self.blocks_pre = nn.ModuleList([make_layer(has_attn_res=(i > 0)) for i in range(cfg.l_pre)])
        core_q = cfg.k_loops if cfg.per_loop_queries else 1
        self.blocks_core = nn.ModuleList(
            [
                make_layer(has_attn_res=(cfg.l_pre > 0 or i > 0 or cfg.k_loops > 1), n_q=core_q)
                for i in range(cfg.l_core)
            ]
        )
        self.blocks_post = nn.ModuleList([make_layer(has_attn_res=True) for _ in range(cfg.l_post)])

        self.output_res_query = nn.Parameter(torch.zeros(cfg.d_model))
        self.final_norm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        # RoPE inverse frequencies (1D over head_dim, or 2D split half/half over head_dim//2)
        if cfg.rope_mode == "1d":
            inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, cfg.head_dim, 2, dtype=torch.float32) / cfg.head_dim))
            self.register_buffer("rope_inv_freq_1d", inv_freq, persistent=False)
            self.register_buffer("rope_inv_freq_2d", torch.empty(0), persistent=False)
        else:
            half_d = cfg.head_dim // 2
            inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, half_d, 2, dtype=torch.float32) / half_d))
            self.register_buffer("rope_inv_freq_1d", torch.empty(0), persistent=False)
            self.register_buffer("rope_inv_freq_2d", inv_freq, persistent=False)

        if char_widths is None:
            cw = torch.ones(cfg.vocab_size, dtype=torch.int32)
            for sid in (0, cfg.bos_id, cfg.eos_id, cfg.art_id, cfg.nl_id):
                if 0 <= sid < cfg.vocab_size:
                    cw[sid] = 0
        else:
            cw = char_widths.to(torch.int32).clone()
        self.register_buffer("char_widths", cw, persistent=True)

        self._init_weights()

    def _init_weights(self) -> None:
        base_std = 0.02
        resid_std = base_std / math.sqrt(2.0 * self.cfg.l_eff)

        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=base_std)
        nn.init.normal_(self.lm_head.weight, mean=0.0, std=base_std)
        nn.init.ones_(self.tok_emb_norm.weight)
        nn.init.ones_(self.final_norm.weight)
        nn.init.zeros_(self.output_res_query)

        for stage in (self.blocks_pre, self.blocks_core, self.blocks_post):
            for blk in stage:
                for lin in (blk.q_proj, blk.k_proj, blk.v_proj, blk.mlp.w_gate, blk.mlp.w_up):
                    nn.init.normal_(lin.weight, mean=0.0, std=base_std)
                if blk.g_proj is not None:
                    nn.init.normal_(blk.g_proj.weight, mean=0.0, std=base_std)
                nn.init.normal_(blk.o_proj.weight, mean=0.0, std=resid_std)
                nn.init.normal_(blk.mlp.w_down.weight, mean=0.0, std=resid_std)
                nn.init.ones_(blk.attn_norm.weight)
                nn.init.ones_(blk.mlp_norm.weight)
                if blk.attn_res_query is not None:
                    nn.init.zeros_(blk.attn_res_query)
                nn.init.zeros_(blk.ffn_res_query)

    def compute_rope_cos_sin(
        self, idx: torch.Tensor, acc_dtype: torch.dtype = torch.float32
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute (cos, sin) of shape (B_or_1, 1, T, head_dim // 2) for 1D or 2D RoPE."""
        cfg = self.cfg
        b, t = idx.shape
        device = idx.device
        if cfg.rope_mode == "1d":
            pos = torch.arange(t, device=device, dtype=acc_dtype)
            angles = torch.outer(pos, self.rope_inv_freq_1d.to(acc_dtype))  # (T, D/2)
            return torch.cos(angles)[None, None, :, :], torch.sin(angles)[None, None, :, :]

        row, col = compute_2d_coords(
            idx, self.char_widths, cfg.nl_id, cfg.bos_id, cfg.eos_id, cfg.art_id
        )
        inv = self.rope_inv_freq_2d.to(acc_dtype)  # (D/4,)
        ang_r = row.to(acc_dtype).unsqueeze(-1) * inv  # (B, T, D/4)
        col_scaled = col.to(acc_dtype) * cfg.rope_col_scale if cfg.rope_col_scale != 1.0 else col.to(acc_dtype)
        ang_c = col_scaled.unsqueeze(-1) * inv         # (B, T, D/4)
        angles = torch.cat((ang_r, ang_c), dim=-1)     # (B, T, D/2)
        return torch.cos(angles).unsqueeze(1), torch.sin(angles).unsqueeze(1)

    def build_commit_schedule(self, device: torch.device) -> dict:
        cfg = self.cfg
        eye = torch.eye(cfg.r_max, dtype=torch.bool, device=device)
        n_pre = cfg.l_pre // cfg.s_depth
        n_core = cfg.l_core // cfg.s_depth
        n_post = cfg.l_post // cfg.s_depth
        pre_commits = eye[0:n_pre].clone()
        core_commits = [eye[n_pre + p * n_core : n_pre + (p + 1) * n_core].clone() for p in range(cfg.k_loops)]
        post_by_loop = [
            eye[n_pre + (p + 1) * n_core : n_pre + (p + 1) * n_core + n_post].clone() for p in range(cfg.k_loops)
        ]
        return {
            "pre": pre_commits,
            "core": core_commits,
            "post_by_loop": post_by_loop,
            "post_final": post_by_loop[-1],
        }

    def make_stage_passes(self, compile_stages: bool = False, use_grad_ckpt: bool = False) -> tuple:
        cfg = self.cfg
        pre = StagePass(
            self.blocks_pre, cfg.s_depth, cfg.w_local, cfg.w_last, cfg.rms_norm_eps,
            is_first_stage=True, use_grad_ckpt=use_grad_ckpt,
        )
        core = StagePass(
            self.blocks_core, cfg.s_depth, cfg.w_local, cfg.w_last, cfg.rms_norm_eps,
            is_first_stage=(cfg.l_pre == 0), use_grad_ckpt=use_grad_ckpt,
        )
        post = StagePass(
            self.blocks_post, cfg.s_depth, cfg.w_local, cfg.w_last, cfg.rms_norm_eps,
            is_first_stage=False, use_grad_ckpt=use_grad_ckpt,
        )
        readout = OutputReadout(self)
        if compile_stages:
            pre = torch.compile(pre)
            core = torch.compile(core)
            post = torch.compile(post)
            readout = torch.compile(readout)
        return pre, core, post, readout

    def forward_modular(
        self,
        idx: torch.Tensor,
        pre_fn,
        core_fn,
        post_fn,
        readout_fn,
        commits: dict,
        bm_local: BlockMask | None = None,
        bm_last: BlockMask | None = None,
        dm_local: torch.Tensor | None = None,
        dm_last: torch.Tensor | None = None,
        return_all_loops: bool = False,
    ) -> torch.Tensor | list[torch.Tensor]:
        """Full-sequence parallel forward returning final post-final_norm hidden states (or list per loop)."""
        cfg = self.cfg
        b, t = idx.shape
        device = idx.device

        cur = self.tok_emb_norm(self.tok_emb(idx))
        dt = cur.dtype
        acc_dtype = torch.float64 if dt == torch.float64 else torch.float32
        cos, sin = self.compute_rope_cos_sin(idx, acc_dtype=acc_dtype)

        stack_buf = torch.zeros((cfg.r_max, b, t, cfg.d_model), device=device, dtype=dt)
        valid_mask = torch.zeros((cfg.r_max,), dtype=torch.bool, device=device)

        if cfg.l_pre > 0:
            stack_buf, valid_mask, cur = pre_fn(
                stack_buf, valid_mask, cur, commits["pre"], cos, sin, bm_local, bm_last, dm_local, dm_last, 0
            )

        loop_outs: list[torch.Tensor] = []
        for p in range(cfg.k_loops):
            stack_buf, valid_mask, cur = core_fn(
                stack_buf, valid_mask, cur, commits["core"][p], cos, sin, bm_local, bm_last, dm_local, dm_last, p
            )
            if return_all_loops and cfg.k_loops > 1:
                if cfg.deep_supervision == "full_coda" and cfg.l_post > 0:
                    st_p, vm_p, cur_p = post_fn(
                        stack_buf, valid_mask, cur, commits["post_by_loop"][p],
                        cos, sin, bm_local, bm_last, dm_local, dm_last, 0
                    )
                    loop_outs.append(readout_fn(st_p, vm_p, cur_p))
                elif p == cfg.k_loops - 1 and cfg.l_post > 0:
                    st_p, vm_p, cur_p = post_fn(
                        stack_buf, valid_mask, cur, commits["post_final"],
                        cos, sin, bm_local, bm_last, dm_local, dm_last, 0
                    )
                    loop_outs.append(readout_fn(st_p, vm_p, cur_p))
                else:
                    loop_outs.append(readout_fn(stack_buf, valid_mask, cur))

        if return_all_loops and cfg.k_loops > 1:
            return loop_outs

        if cfg.l_post > 0:
            stack_buf, valid_mask, cur = post_fn(
                stack_buf, valid_mask, cur, commits["post_final"], cos, sin, bm_local, bm_last, dm_local, dm_last, 0
            )
        return readout_fn(stack_buf, valid_mask, cur)


# ---------------------------------------------------------------------------
# Mandatory FP64 Verification Suite (BRL_SWA_SPEC.md Section 7 + 2D RoPE Checks)
# ---------------------------------------------------------------------------

def _ref_list_depth_mix(stack: list[torch.Tensor], cur: torch.Tensor, q: torch.Tensor, eps: float) -> torch.Tensor:
    c_hat = unit_rms(cur, eps=eps)
    if not stack:
        return c_hat
    src = torch.stack((*stack, c_hat), dim=0)
    logits = torch.einsum("rbtd,d->rbt", src, q) * (cur.size(-1) ** -0.5)
    w = F.softmax(logits, dim=0)
    return torch.einsum("rbt,rbtd->btd", w, src)


def verify_model_fp64(model: SandwichLoopedTransformer, device: torch.device) -> None:
    """Run FP64 checks: DepthMix q=0, static vs list-ref, 2D RoPE causality & relative invariance, grads."""
    cfg = model.cfg
    m64 = SandwichLoopedTransformer(cfg, char_widths=model.char_widths.cpu()).to(device).double().eval()
    m64.load_state_dict({k: (v.double() if v.is_floating_point() else v) for k, v in model.state_dict().items()})

    # 1. DepthMix q=0 exact arithmetic mean check
    b0 = unit_rms(torch.randn(2, 5, cfg.d_model, device=device, dtype=torch.float64), eps=cfg.rms_norm_eps)
    b1 = unit_rms(torch.randn(2, 5, cfg.d_model, device=device, dtype=torch.float64), eps=cfg.rms_norm_eps)
    cur = torch.randn(2, 5, cfg.d_model, device=device, dtype=torch.float64) * 3.7
    q0 = torch.zeros(cfg.d_model, device=device, dtype=torch.float64)
    buf = torch.zeros((cfg.r_max, 2, 5, cfg.d_model), device=device, dtype=torch.float64)
    buf[0], buf[1] = b0, b1
    vm = torch.zeros((cfg.r_max,), dtype=torch.bool, device=device)
    vm[:2] = True
    got_dm = depth_mix_masked(buf, vm, cur, q0, eps=cfg.rms_norm_eps)
    ref_dm = (b0 + b1 + unit_rms(cur, eps=cfg.rms_norm_eps)) / 3.0
    dm_diff = (got_dm - ref_dm).abs().max().item()
    assert dm_diff < 1e-12, f"DepthMix q=0 mismatch: {dm_diff}"

    # 2. 2D RoPE coordinate causality & exact relative translation invariance
    t_test = 32
    x_idx = torch.randint(4, min(50, cfg.vocab_size), (2, t_test), device=device)
    x_idx[:, 0] = cfg.bos_id
    x_idx[:, 5] = cfg.art_id
    x_idx[:, 12] = cfg.nl_id
    x_idx[:, 20] = cfg.nl_id
    x_idx[:, 25] = cfg.eos_id
    x_idx[:, 26] = cfg.bos_id

    if cfg.rope_mode != "1d":
        r1, c1 = compute_2d_coords(x_idx, m64.char_widths, cfg.nl_id, cfg.bos_id, cfg.eos_id, cfg.art_id)
        x_pert = x_idx.clone()
        x_pert[:, 16:] = cfg.nl_id  # perturb future tokens
        r2, c2 = compute_2d_coords(x_pert, m64.char_widths, cfg.nl_id, cfg.bos_id, cfg.eos_id, cfg.art_id)
        assert torch.equal(r1[:, :16], r2[:, :16]) and torch.equal(c1[:, :16], c2[:, :16]), "2D coord future leak!"
        # Check relative inner-product invariance under (row + dr, col + dc) shift
        q_v = torch.randn(1, 1, 1, cfg.head_dim, device=device, dtype=torch.float64)
        k_v = torch.randn(1, 1, 1, cfg.head_dim, device=device, dtype=torch.float64)
        inv = m64.rope_inv_freq_2d.double()
        def rot_pair(r, c):
            ang = torch.cat((r * inv, c * inv), dim=-1)[None, None, None, :]
            return torch.cos(ang), torch.sin(ang)
        cq1, sq1 = rot_pair(torch.tensor(5.0, device=device, dtype=torch.float64), torch.tensor(12.0, device=device, dtype=torch.float64))
        ck1, sk1 = rot_pair(torch.tensor(3.0, device=device, dtype=torch.float64), torch.tensor(12.0, device=device, dtype=torch.float64))
        cq2, sq2 = rot_pair(torch.tensor(105.0, device=device, dtype=torch.float64), torch.tensor(42.0, device=device, dtype=torch.float64))
        ck2, sk2 = rot_pair(torch.tensor(103.0, device=device, dtype=torch.float64), torch.tensor(42.0, device=device, dtype=torch.float64))
        dot1 = (apply_rope_batched(q_v, cq1, sq1) * apply_rope_batched(k_v, ck1, sk1)).sum().item()
        dot2 = (apply_rope_batched(q_v, cq2, sq2) * apply_rope_batched(k_v, ck2, sk2)).sum().item()
        rope_inv_diff = abs(dot1 - dot2)
        assert rope_inv_diff < 1e-12, f"2D RoPE translation invariance failed: {rope_inv_diff}"
    else:
        rope_inv_diff = 0.0

    # 3. Static-buffer modular pass vs dynamic list-stack reference equivalence
    dm_local = make_dense_swa_mask(t_test, cfg.w_local, device)
    dm_last = make_dense_swa_mask(t_test, cfg.w_last, device)
    commits = m64.build_commit_schedule(device)
    pre64, core64, post64, ro64 = m64.make_stage_passes(compile_stages=False)

    with torch.no_grad():
        cos, sin = m64.compute_rope_cos_sin(x_idx, acc_dtype=torch.float64)
        h0 = m64.tok_emb_norm(m64.tok_emb(x_idx))
        st: list[torch.Tensor] = []
        c = h0

        def run_stage_ref(blocks, is_first, loop_idx=0):
            nonlocal c
            for li, blk in enumerate(blocks):
                is_last = (li % cfg.s_depth) == (cfg.s_depth - 1)
                dm = dm_last if is_last else dm_local
                w = cfg.w_last if is_last else cfg.w_local
                qa = blk.get_attn_query(loop_idx)
                u_a = c if ((is_first and li == 0) or qa is None) else _ref_list_depth_mix(st, c, qa, cfg.rms_norm_eps)
                ao = blk.run_attention(u_a, cos, sin, None, dm, w)
                if li % cfg.s_depth == 0:
                    st.append(unit_rms(c, cfg.rms_norm_eps))
                    c = ao
                else:
                    c = c + ao
                c = c + blk.run_ffn(_ref_list_depth_mix(st, c, blk.get_ffn_query(loop_idx), cfg.rms_norm_eps))

        run_stage_ref(m64.blocks_pre, is_first=True)
        for p in range(cfg.k_loops):
            run_stage_ref(m64.blocks_core, is_first=(cfg.l_pre == 0 and p == 0), loop_idx=p)
        run_stage_ref(m64.blocks_post, is_first=False)
        z_ref = m64.final_norm(_ref_list_depth_mix(st, c, m64.output_res_query, cfg.rms_norm_eps))

        z_mod = m64.forward_modular(x_idx, pre64, core64, post64, ro64, commits, dm_local=dm_local, dm_last=dm_last)
        diff_mod = (z_ref - z_mod).abs().max().item()
        assert diff_mod < 1e-12, f"Modular vs list-ref mismatch: {diff_mod}"

    # 4. Strict causality + non-trivial gradient flow to tok_emb & all *_res_query at q=0 init
    cos_1, sin_1 = m64.compute_rope_cos_sin(x_idx[:1], acc_dtype=torch.float64)
    embs_in = torch.randn((1, t_test, cfg.d_model), device=device, dtype=torch.float64, requires_grad=True)
    cur_g = m64.tok_emb_norm(embs_in)
    sb = torch.zeros((cfg.r_max, 1, t_test, cfg.d_model), device=device, dtype=torch.float64)
    vm_g = torch.zeros((cfg.r_max,), dtype=torch.bool, device=device)
    if cfg.l_pre > 0:
        sb, vm_g, cur_g = pre64(sb, vm_g, cur_g, commits["pre"], cos_1, sin_1, None, None, dm_local, dm_last, 0)
    for p in range(cfg.k_loops):
        sb, vm_g, cur_g = core64(sb, vm_g, cur_g, commits["core"][p], cos_1, sin_1, None, None, dm_local, dm_last, p)
    if cfg.l_post > 0:
        sb, vm_g, cur_g = post64(sb, vm_g, cur_g, commits["post_final"], cos_1, sin_1, None, None, dm_local, dm_last, 0)
    z_g = ro64(sb, vm_g, cur_g)

    mid = t_test // 2
    g_mid = torch.autograd.grad(z_g[0, mid].sum(), embs_in, retain_graph=True)[0]
    future_grad = g_mid[0, mid + 1 :].abs().max().item()
    assert future_grad == 0.0, f"Future token gradient leak: {future_grad}"

    q_params = [p for n, p in m64.named_parameters() if "res_query" in n]
    q_grads = torch.autograd.grad(z_g.pow(2).mean(), q_params)
    min_qg = min(g.abs().max().item() for g in q_grads)
    assert min_qg > 0.0, f"Zero gradient to AttnRes query at init: {min_qg}"

    print(
        f"[PASS] FP64 sanity ({cfg.l_pre}/{cfg.l_core}x{cfg.k_loops}/{cfg.l_post}, "
        f"L_eff={cfg.l_eff}, S_depth={cfg.s_depth}, R_max={cfg.r_max}, "
        f"W=({cfg.w_local},{cfg.w_last}), rope={cfg.rope_mode}): "
        f"dm_q0={dm_diff:.1e} | rope_inv={rope_inv_diff:.1e} | mod_ref={diff_mod:.1e} | "
        f"future_grad={future_grad:.1e} | min_qgrad={min_qg:.1e}",
        flush=True,
    )
