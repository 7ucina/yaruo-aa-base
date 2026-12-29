"""Moonlight Muon + AdamW hybrid optimizer and Warmup-Stable-Decay (WSD) schedule.

Follows ~/ML/SPEC.md Section 2 and ~/ML/persistence/BRL_SWA_SPEC.md Section 5.3:
  - Hidden 2D weights inside transformer blocks (q/k/v/g/o_proj, SwiGLU w_gate/w_up/w_down) -> Moonlight Muon (wd=0.01)
  - I/O 2D tables (tok_emb, lm_head) -> AdamW (wd=0.0)
  - Norms & Block AttnRes queries (RMSNorm.weight, *_res_query) -> AdamW (wd=0.0)
"""

from __future__ import annotations

import math
from typing import Iterable

import torch
import torch.nn as nn


def zeropower_via_newtonschulz5(g: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """5-step quintic Newton-Schulz orthogonalization in bfloat16 for a 2D matrix (A, B)."""
    assert g.ndim == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    x = g.to(torch.bfloat16)
    transposed = x.size(0) > x.size(1)
    if transposed:
        x = x.T
    x = x / (x.norm() + eps)
    for _ in range(steps):
        a_mat = x @ x.T
        b_mat = b * a_mat + c * (a_mat @ a_mat)
        x = a * x + b_mat @ x
    if transposed:
        x = x.T
    return x


def zeropower_via_newtonschulz5_batched(g: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """Batched 5-step quintic Newton-Schulz in bfloat16 for (N, A, B) stacks of same-shape 2D matrices."""
    assert g.ndim == 3
    a, b, c = (3.4445, -4.7750, 2.0315)
    x = g.to(torch.bfloat16)
    transposed = x.size(1) > x.size(2)
    if transposed:
        x = x.transpose(1, 2)
    norms = x.flatten(1).norm(dim=1).view(-1, 1, 1)
    x = x / (norms + eps)
    for _ in range(steps):
        a_mat = torch.bmm(x, x.transpose(1, 2))
        b_mat = b * a_mat + c * torch.bmm(a_mat, a_mat)
        x = a * x + torch.bmm(b_mat, x)
    if transposed:
        x = x.transpose(1, 2)
    return x


class MoonlightMuon(torch.optim.Optimizer):
    """Muon optimizer with Moonlight RMS-matched scaling (0.2 * sqrt(max(A, B))), decoupled WD, and shape-batched NS."""

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 2e-3,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        weight_decay: float = 0.01,
        compile_ns: bool = False,
    ) -> None:
        defaults = dict(
            lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            weight_decay=weight_decay,
        )
        super().__init__(params, defaults)
        self._ns_batched = (
            torch.compile(zeropower_via_newtonschulz5_batched)
            if compile_ns
            else zeropower_via_newtonschulz5_batched
        )
        for group in self.param_groups:
            for p in group["params"]:
                if p.ndim != 2:
                    raise ValueError(f"MoonlightMuon only accepts 2D parameters, got shape {tuple(p.shape)}")

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            mu = group["momentum"]
            nesterov = group["nesterov"]
            ns_steps = group["ns_steps"]
            wd = group["weight_decay"]

            # Bucket parameters by exact 2D shape so Newton-Schulz runs in 3 batched bmm calls instead of 100+ loops
            buckets: dict[tuple[int, int], list[torch.nn.Parameter]] = {}
            for p in group["params"]:
                if p.grad is None:
                    continue
                buckets.setdefault((p.shape[0], p.shape[1]), []).append(p)

            for shape, plist in buckets.items():
                grads = []
                bufs = []
                for p in plist:
                    g = p.grad
                    grads.append(g if g.dtype == torch.float32 else g.float())
                    state = self.state[p]
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(g, dtype=torch.float32)
                    bufs.append(state["momentum_buffer"])

                # Fused multi-tensor momentum update across all matrices in this shape bucket
                torch._foreach_mul_(bufs, mu)
                torch._foreach_add_(bufs, grads)
                ms = torch._foreach_add(grads, bufs, alpha=mu) if nesterov else bufs

                m_stack = torch.stack(ms, dim=0)  # (N, A, B)
                o_stack = self._ns_batched(m_stack, steps=ns_steps)
                scale = 0.2 * math.sqrt(max(shape))
                updates = list(o_stack.to(plist[0].dtype).unbind(0))
                if wd != 0.0:
                    torch._foreach_mul_(plist, 1.0 - lr * wd)
                torch._foreach_add_(plist, updates, alpha=-lr * scale)

        return loss


class HybridMuonAdamW:
    """Unified wrapper managing Muon (2D block weights) + AdamW (tok_emb, lm_head, norms, AttnRes queries)."""

    def __init__(
        self,
        muon: MoonlightMuon,
        adamw: torch.optim.AdamW,
        param_counts: dict[str, int],
        adamw_lr_mult: float = 1.0,
    ) -> None:
        self.muon = muon
        self.adamw = adamw
        self.param_counts = param_counts
        self.adamw_lr_mult = adamw_lr_mult

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.muon.zero_grad(set_to_none=set_to_none)
        self.adamw.zero_grad(set_to_none=set_to_none)

    def step(self) -> None:
        self.muon.step()
        self.adamw.step()

    def set_lr(self, lr: float) -> None:
        for g in self.muon.param_groups:
            g["lr"] = lr
        for g in self.adamw.param_groups:
            g["lr"] = lr * self.adamw_lr_mult


def build_optimizer(
    model: nn.Module,
    lr: float = 2e-3,
    weight_decay: float = 0.01,
    adamw_lr_mult: float = 1.0,
    compile_ns: bool = True,
    device_type: str = "cuda",
) -> HybridMuonAdamW:
    """Partition model parameters per SPEC.md & BRL_SWA_SPEC.md with strict sanity assertions."""
    muon_params: list[nn.Parameter] = []
    adamw_io_2d: list[nn.Parameter] = []
    adamw_nodecay: list[nn.Parameter] = []

    seen_ids: set[int] = set()
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]

    for name, p in trainable:
        if id(p) in seen_ids:
            raise AssertionError(f"Duplicate/tied parameter detected ({name}); untied embeddings required.")
        seen_ids.add(id(p))

        clean = name.removeprefix("_orig_mod.")
        is_block = clean.startswith(("blocks_pre.", "blocks_core.", "blocks_post."))
        is_io = clean.startswith(("tok_emb.", "lm_head."))
        is_res_query = "res_query" in clean

        if is_res_query or p.ndim < 2:
            adamw_nodecay.append(p)
        elif p.ndim == 2 and is_block and not is_io:
            muon_params.append(p)
        else:
            adamw_io_2d.append(p)

    nodecay_ids = {id(p) for p in adamw_nodecay}
    for name, p in trainable:
        if "res_query" in name:
            assert id(p) in nodecay_ids, f"AttnRes query {name} must route to AdamW wd=0!"

    assert len(muon_params) + len(adamw_io_2d) + len(adamw_nodecay) == len(trainable)

    counts = {
        "muon_params": sum(p.numel() for p in muon_params),
        "adamw_io_2d_params": sum(p.numel() for p in adamw_io_2d),
        "adamw_nodecay_params": sum(p.numel() for p in adamw_nodecay),
        "total_params": sum(p.numel() for _, p in trainable),
    }
    assert counts["muon_params"] + counts["adamw_io_2d_params"] + counts["adamw_nodecay_params"] == counts["total_params"]

    muon = MoonlightMuon(
        muon_params,
        lr=lr,
        momentum=0.95,
        nesterov=True,
        ns_steps=5,
        weight_decay=weight_decay,
        compile_ns=compile_ns,
    )
    adamw = torch.optim.AdamW(
        [
            {"params": adamw_io_2d, "weight_decay": 0.0},
            {"params": adamw_nodecay, "weight_decay": 0.0},
        ],
        lr=lr * adamw_lr_mult,
        betas=(0.9, 0.95),
        eps=1e-8,
        fused=(device_type == "cuda"),
    )
    return HybridMuonAdamW(muon=muon, adamw=adamw, param_counts=counts, adamw_lr_mult=adamw_lr_mult)


def get_wsd_lr(
    step: int,
    total_steps: int,
    peak_lr: float,
    warmup_steps: int = 100,
    min_lr_ratio: float = 0.0,
    decay_type: str = "linear",
    decay_frac: float = 0.2,
) -> float:
    """Warmup-Stable-Decay LR schedule: linear warmup -> (1 - decay_frac) stable -> decay_frac cooldown.

    Supports decay_type in {'linear', 'sqrt' (1 - sqrt(p)), 'cosine'}.
    """
    if warmup_steps > 0 and step < warmup_steps:
        return peak_lr * float(step + 1) / float(warmup_steps)
    progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
    stable_end = 1.0 - decay_frac
    if progress < stable_end:
        return peak_lr
    decay_prog = min(1.0, max(0.0, (progress - stable_end) / max(1e-9, decay_frac)))
    if decay_type == "sqrt":
        factor = 1.0 - math.sqrt(decay_prog)
    elif decay_type == "cosine":
        factor = 0.5 * (1.0 + math.cos(math.pi * decay_prog))
    else:
        factor = 1.0 - decay_prog
    return peak_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * factor)
