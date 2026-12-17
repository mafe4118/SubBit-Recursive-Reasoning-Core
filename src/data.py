"""TinyStories dataset preparation and deterministic memory-mapped batch sampler."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .tokenizer import SimpleTokenizer, train_bpe_tokenizer


def _write_stories_split(
    split: str,
    limit: int,
    out_path: Path,
) -> list[str]:
    from datasets import load_dataset

    ds = load_dataset("roneneldan/TinyStories", split=split, streaming=True)
    stories: list[str] = []
    for row in ds:
        text = (row.get("text") or "").strip()
        if text:
            stories.append(text)
            if len(stories) >= limit:
                break

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n\n".join(stories), encoding="utf-8")
    return stories


def _encode_stories(stories: list[str], tok: SimpleTokenizer, out_path: Path) -> Path:
    all_ids: list[int] = []
    bos = tok.bos_id
    eos = tok.eos_id
    for s in stories:
        all_ids.append(bos)
        all_ids.extend(tok.encode(s, add_bos=False, add_eos=False))
        all_ids.append(eos)

    arr = np.asarray(all_ids, dtype=np.uint16)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_path, arr)
    return out_path


def prepare_tinystories(
    data_dir: Path,
    train_stories: int = 20000,
    val_stories: int = 1000,
    vocab_size: int = 4096,
) -> dict[str, Path]:
    """Download/stream TinyStories subset, train BPE tokenizer, and save uint16 token arrays."""
    data_dir = Path(data_dir)
    train_txt = data_dir / "tinystories_train.txt"
    val_txt = data_dir / "tinystories_val.txt"
    tok_path = data_dir / "tokenizer.json"
    train_npy = data_dir / "train_tokens.npy"
    val_npy = data_dir / "val_tokens.npy"

    if train_npy.exists() and val_npy.exists() and tok_path.exists():
        return {
            "tokenizer": tok_path,
            "train_tokens": train_npy,
            "val_tokens": val_npy,
        }

    train_list = (
        train_txt.read_text(encoding="utf-8").split("\n\n")
        if train_txt.exists()
        else _write_stories_split("train", train_stories, train_txt)
    )
    val_list = (
        val_txt.read_text(encoding="utf-8").split("\n\n")
        if val_txt.exists()
        else _write_stories_split("validation", val_stories, val_txt)
    )

    if not tok_path.exists():
        train_bpe_tokenizer(train_txt, tok_path, vocab_size=vocab_size)
    tok = SimpleTokenizer.from_file(tok_path)

    if not train_npy.exists():
        _encode_stories(train_list, tok, train_npy)
    if not val_npy.exists():
        _encode_stories(val_list, tok, val_npy)

    return {
        "tokenizer": tok_path,
        "train_tokens": train_npy,
        "val_tokens": val_npy,
    }


class TokenBatchSampler:
    """Deterministic memory-mapped token batch sampler for causal LM training."""

    def __init__(
        self,
        tokens_path: Path,
        batch_size: int,
        seq_len: int,
        seed: int = 42,
    ) -> None:
        self.tokens = np.load(tokens_path, mmap_mode="r")
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.rng = np.random.default_rng(seed)

        self.max_start = len(self.tokens) - seq_len - 1
        if self.max_start <= 0:
            raise ValueError(
                f"Token array too short ({len(self.tokens)}) for seq_len={seq_len}"
            )

    def next_batch(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        starts = self.rng.integers(0, self.max_start, size=self.batch_size)
        x_np = np.stack([self.tokens[s : s + self.seq_len] for s in starts]).astype(np.int64)
        y_np = np.stack([self.tokens[s + 1 : s + 1 + self.seq_len] for s in starts]).astype(
            np.int64
        )
        x = torch.from_numpy(x_np).to(device)
        y = torch.from_numpy(y_np).to(device)
        return x, y
