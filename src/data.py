"""Dataset preparation (1anon8anon1/yaruo-mlt-aa) and pinned-memory async epoch dataloader."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import queue
import tempfile
import threading
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

URLS = [
    f"https://huggingface.co/datasets/1anon8anon1/yaruo-mlt-aa/resolve/main/data/train-0000{i}-of-00004.parquet"
    for i in range(4)
]

SPECIAL_TOKENS = ["<PAD>", "<BOS>", "<EOS>", "<ART>"]
PAD_ID, BOS_ID, EOS_ID, ART_ID = 0, 1, 2, 3
MIN_LINES = 2
MAX_CHARS = 16384
VAL_FRACTION_MOD = 50  # 2% held out deterministically by source_file


def load_memmap(path: Path) -> np.ndarray:
    return np.memmap(path, dtype=np.uint16, mode="r")


def build_fixed_val_windows(
    val_data: np.ndarray, seq_len: int, n_windows: int
) -> list[tuple[np.ndarray, np.ndarray]]:
    max_start = len(val_data) - seq_len - 1
    assert max_start > 0
    starts = np.linspace(0, max_start, n_windows, dtype=np.int64)
    windows = []
    for s in starts:
        chunk = np.asarray(val_data[s : s + seq_len + 1], dtype=np.int64)
        windows.append((chunk[:-1], chunk[1:]))
    return windows


def compute_art_token_mask(x: torch.Tensor, bos_id: int, art_id: int, eos_id: int) -> torch.Tensor:
    """Boolean mask (B, T) True for target positions inside art body (after <ART> through <EOS>)."""
    b, t = x.shape
    x_np = x.cpu().numpy()
    m_np = np.zeros((b, t), dtype=np.bool_)
    for i in range(b):
        in_art = False
        row = x_np[i]
        for tok in row:
            if tok == eos_id:
                in_art = True
                break
            if tok == bos_id or tok == art_id:
                in_art = False
                break
        for j in range(t):
            tok = row[j]
            if tok == art_id:
                in_art = True
            elif tok == eos_id or tok == bos_id:
                in_art = False
            m_np[i, j] = in_art
    return torch.from_numpy(m_np).to(x.device)


class PrefetchBatchLoader:
    """Background pinned-memory prefetcher supporting without-replacement epoch shuffling or random sampling."""

    def __init__(
        self,
        train_data: np.ndarray,
        batch_size: int,
        seq_len: int,
        seed: int,
        device: torch.device,
        mode: str = "epoch",
        prefetch: int = 4,
    ) -> None:
        self.train_data = train_data
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.device = device
        self.mode = mode
        self.use_pin = device.type == "cuda"
        self.rng = np.random.default_rng(seed)
        self._q: queue.Queue[tuple[torch.Tensor, torch.Tensor]] = queue.Queue(maxsize=prefetch)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def _epoch_starts(self) -> np.ndarray:
        n_tok = len(self.train_data)
        max_phase = min(self.seq_len, max(1, n_tok - self.seq_len - 1))
        phase = int(self.rng.integers(0, max_phase))
        n_chunks = (n_tok - 1 - phase) // self.seq_len
        if n_chunks < self.batch_size:
            max_start = n_tok - self.seq_len - 1
            return self.rng.integers(0, max_start, size=max(self.batch_size * 4, 16), dtype=np.int64)
        starts = phase + np.arange(n_chunks, dtype=np.int64) * self.seq_len
        self.rng.shuffle(starts)
        return starts

    def _worker(self) -> None:
        max_start = len(self.train_data) - self.seq_len - 1
        perm = self._epoch_starts() if self.mode == "epoch" else None
        cursor = 0
        while not self._stop.is_set():
            if self.mode == "epoch":
                assert perm is not None
                if cursor + self.batch_size > len(perm):
                    perm = self._epoch_starts()
                    cursor = 0
                starts = perm[cursor : cursor + self.batch_size]
                cursor += self.batch_size
            else:
                starts = self.rng.integers(0, max_start, size=self.batch_size, dtype=np.int64)

            xs = np.empty((self.batch_size, self.seq_len), dtype=np.int64)
            ys = np.empty((self.batch_size, self.seq_len), dtype=np.int64)
            for i, s in enumerate(starts):
                chunk = self.train_data[s : s + self.seq_len + 1]
                xs[i] = chunk[:-1]
                ys[i] = chunk[1:]

            xt, yt = torch.from_numpy(xs), torch.from_numpy(ys)
            if self.use_pin:
                xt, yt = xt.pin_memory(), yt.pin_memory()
            while not self._stop.is_set():
                try:
                    self._q.put((xt, yt), timeout=0.2)
                    break
                except queue.Full:
                    continue

    def next_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        xt, yt = self._q.get()
        return (
            xt.to(self.device, non_blocking=self.use_pin),
            yt.to(self.device, non_blocking=self.use_pin),
        )

    def stop(self) -> None:
        self._stop.set()


# ---------------------------------------------------------------------------
# Dataset download & tokenization CLI: `python -m src.data --out-dir data`
# ---------------------------------------------------------------------------

def _is_val_source(source_file: str) -> bool:
    h = hashlib.sha256(source_file.encode("utf-8")).digest()
    return int.from_bytes(h[:4], "little") % VAL_FRACTION_MOD == 0


def _download_shard(args: tuple[int, str, str]) -> str:
    import requests
    idx, url, tmp_dir = args
    out_path = os.path.join(tmp_dir, f"shard_{idx}.parquet")
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(out_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=2 * 1024 * 1024):
                if chunk:
                    f.write(chunk)
    return out_path


def _count_chars(path: str) -> tuple[Counter, int, int]:
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(path)
    counts: Counter = Counter()
    n_kept = 0
    n_total = 0
    for batch in pf.iter_batches(batch_size=50000, columns=["category", "mlt_name", "text", "n_lines", "n_chars"]):
        cats = batch["category"].to_pylist()
        names = batch["mlt_name"].to_pylist()
        texts = batch["text"].to_pylist()
        n_lines = batch["n_lines"].to_pylist()
        n_chars = batch["n_chars"].to_pylist()
        n_total += len(texts)
        kept = []
        for cat, name, text, nl, nc in zip(cats, names, texts, n_lines, n_chars):
            if nl < MIN_LINES or nc > MAX_CHARS or not text:
                continue
            n_kept += 1
            kept.append(f"{cat} | {name}")
            kept.append(text)
        counts.update("".join(kept))
    return counts, n_kept, n_total


def _encode_shard(args: tuple[int, str, dict[str, int], str]) -> dict:
    import pyarrow.parquet as pq
    idx, path, char_to_id, out_dir = args
    pf = pq.ParquetFile(path)
    train_path = os.path.join(out_dir, f"_tmp_train_{idx}.bin")
    val_path = os.path.join(out_dir, f"_tmp_val_{idx}.bin")
    tr_toks = va_toks = tr_pcs = va_pcs = 0

    with open(train_path, "wb") as f_tr, open(val_path, "wb") as f_va:
        for batch in pf.iter_batches(
            batch_size=20000,
            columns=["source_file", "category", "mlt_name", "text", "n_lines", "n_chars"],
        ):
            srcs = batch["source_file"].to_pylist()
            cats = batch["category"].to_pylist()
            names = batch["mlt_name"].to_pylist()
            texts = batch["text"].to_pylist()
            n_lines = batch["n_lines"].to_pylist()
            n_chars = batch["n_chars"].to_pylist()
            tr_buf: list[int] = []
            va_buf: list[int] = []
            for src, cat, name, text, nl, nc in zip(srcs, cats, names, texts, n_lines, n_chars):
                if nl < MIN_LINES or nc > MAX_CHARS or not text:
                    continue
                seq = [BOS_ID, *[char_to_id[c] for c in f"{cat} | {name}"], ART_ID, *[char_to_id[c] for c in text], EOS_ID]
                if _is_val_source(src):
                    va_buf.extend(seq)
                    va_toks += len(seq)
                    va_pcs += 1
                else:
                    tr_buf.extend(seq)
                    tr_toks += len(seq)
                    tr_pcs += 1
            if tr_buf:
                np.asarray(tr_buf, dtype=np.uint16).tofile(f_tr)
            if va_buf:
                np.asarray(va_buf, dtype=np.uint16).tofile(f_va)

    return {"idx": idx, "train_path": train_path, "val_path": val_path, "tr_toks": tr_toks, "va_toks": va_toks, "tr_pcs": tr_pcs, "va_pcs": va_pcs}


def _concat_and_remove(parts: list[str], dst: str) -> None:
    with open(dst, "wb") as out:
        for p in parts:
            with open(p, "rb") as inp:
                while buf := inp.read(16 * 1024 * 1024):
                    out.write(buf)
            os.remove(p)


def prepare_dataset(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="yaruo_dl_") as tmp_dir:
        print("[1/4] Downloading 1anon8anon1/yaruo-mlt-aa parquet shards...", flush=True)
        with ProcessPoolExecutor(max_workers=4) as ex:
            shards = list(ex.map(_download_shard, [(i, u, tmp_dir) for i, u in enumerate(URLS)]))

        print("[2/4] Building frequency-sorted character vocabulary...", flush=True)
        with ProcessPoolExecutor(max_workers=4) as ex:
            cnt_res = list(ex.map(_count_chars, shards))
        total_counts: Counter = Counter()
        total_kept = total_rows = 0
        for c, nk, nt in cnt_res:
            total_counts.update(c)
            total_kept += nk
            total_rows += nt

        chars_sorted = [ch for ch, _ in total_counts.most_common()]
        itos = list(SPECIAL_TOKENS) + chars_sorted
        raw_vocab = len(itos)
        padded_vocab = ((raw_vocab + 127) // 128) * 128
        char_to_id = {ch: i + len(SPECIAL_TOKENS) for i, ch in enumerate(chars_sorted)}
        print(f"      Kept {total_kept:,}/{total_rows:,} pieces | vocab {raw_vocab:,} -> {padded_vocab:,}", flush=True)

        print("[3/4] Encoding uint16 train/val shards...", flush=True)
        with ProcessPoolExecutor(max_workers=4) as ex:
            enc_res = list(ex.map(_encode_shard, [(i, p, char_to_id, str(out_dir)) for i, p in enumerate(shards)]))
        enc_res.sort(key=lambda d: d["idx"])

        print("[4/4] Writing train.bin, val.bin, vocab.json...", flush=True)
        _concat_and_remove([r["train_path"] for r in enc_res], str(out_dir / "train.bin"))
        _concat_and_remove([r["val_path"] for r in enc_res], str(out_dir / "val.bin"))

        (out_dir / "vocab.json").write_text(
            json.dumps(
                {
                    "special_tokens": SPECIAL_TOKENS,
                    "pad_id": PAD_ID,
                    "bos_id": BOS_ID,
                    "eos_id": EOS_ID,
                    "art_id": ART_ID,
                    "raw_vocab_size": raw_vocab,
                    "vocab_size": padded_vocab,
                    "itos": itos,
                },
                ensure_ascii=False,
            ) + "\n",
            encoding="utf-8",
        )
        tr_t = sum(r["tr_toks"] for r in enc_res)
        va_t = sum(r["va_toks"] for r in enc_res)
        print(f"[DONE] train={tr_t:,} tok | val={va_t:,} tok | vocab={padded_vocab} | {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Download and tokenize 1anon8anon1/yaruo-mlt-aa.")
    ap.add_argument("--out-dir", default="data")
    prepare_dataset(Path(ap.parse_args().out_dir))
