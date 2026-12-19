"""Held-out validation text that no training recipe uses, scored per source in bits per character.

Bits per character can be compared between tokenizers; perplexity per token cannot.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F

from .streaming_data import EDU_VAL_FILE, chat_row_to_text, is_held_out_article
from .tokenizer import SimpleTokenizer

SOURCES = ("edu", "wiki", "chat")


def write_text_atomic(path: Path, text: str) -> None:
    """Write then rename, so a session killed mid-write leaves no half file behind."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def collect_clean_val_texts(max_chars: int = 450_000) -> dict[str, list[str]]:
    """Stream held-out documents: an unused FineWeb-Edu file, reserved wiki articles, and SmolTalk test splits."""
    from datasets import load_dataset

    def take(texts) -> list[str]:
        out, total = [], 0
        for t in texts:
            if len(t) < 120:
                continue
            out.append(t[:8000])  # no single document may dominate
            total += len(out[-1])
            if total >= max_chars:
                break
        return out

    edu = load_dataset("HuggingFaceFW/fineweb-edu", data_files=EDU_VAL_FILE, split="train", streaming=True)
    wiki = load_dataset("wikimedia/wikipedia", "20231101.simple", split="train", streaming=True)
    # The last articles, so short runs of the old sequential "v10" recipe have not reached them either
    wiki_tail = (r for r in wiki.skip(150_000) if is_held_out_article(r.get("title") or ""))
    everyday = load_dataset("HuggingFaceTB/smoltalk", "everyday-conversations", split="test", streaming=True)
    magpie = load_dataset("HuggingFaceTB/smoltalk", "smol-magpie-ultra", split="test", streaming=True)
    return {
        "edu": take((r.get("text") or "").strip() for r in edu),
        "wiki": take((r.get("text") or "").strip() for r in wiki_tail),
        "chat": take(chat_row_to_text(r) for ds in (everyday, magpie) for r in ds),
    }


def write_clean_val(out_dir: Path, tok: SimpleTokenizer, texts: dict[str, list[str]]) -> None:
    """Save one token file per source, sizes for bits/char, and a combined val_tokens.npy for the trainer."""
    out_dir = Path(out_dir)
    _refuse_foreign_val(out_dir)
    (out_dir / "val_clean").mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "val_clean" / "meta.json"
    meta_path.unlink(missing_ok=True)
    meta, combined = {}, []
    for src in SOURCES:
        ids: list[int] = []
        for doc in texts[src]:
            ids += [tok.bos_id, *tok.encode(doc, add_bos=False, add_eos=False), tok.eos_id]
        np.save(out_dir / "val_clean" / f"{src}.npy", np.asarray(ids, dtype=np.uint16))
        meta[src] = {"docs": len(texts[src]), "chars": sum(map(len, texts[src])), "tokens": len(ids)}
        combined += ids
    np.save(out_dir / "val_tokens.npy", np.asarray(combined, dtype=np.uint16))
    write_text_atomic(meta_path, json.dumps(meta, indent=2))  # last: its presence means everything is complete


def has_clean_val(data_dir: Path) -> bool:
    data_dir = Path(data_dir)
    return (data_dir / "val_clean" / "meta.json").exists() and (data_dir / "val_tokens.npy").exists()


def _refuse_foreign_val(data_dir: Path) -> None:
    """val_clean/ is created before val_tokens.npy, so without it the file is from the old recipe."""
    if (data_dir / "val_tokens.npy").exists() and not (data_dir / "val_clean").exists():
        raise FileExistsError(
            f"{data_dir / 'val_tokens.npy'} was not made by the clean recipe and would be overwritten. "
            "Use a new --data-dir (tokenizer.json can be copied into it)."
        )


def ensure_clean_val(data_dir: Path, tok: SimpleTokenizer, collect: Callable[[], dict[str, list[str]]]) -> None:
    """Build the held-out validation set unless it is already complete."""
    if not has_clean_val(data_dir):
        _refuse_foreign_val(Path(data_dir))  # before the slow download
        write_clean_val(data_dir, tok, collect())


@torch.no_grad()
def evaluate_clean(
    model: torch.nn.Module,
    data_dir: Path,
    device: torch.device,
    seq_len: int = 512,
    batch_size: int = 8,
    max_windows: int = 10_000,
    amp_dtype: torch.dtype | None = None,
) -> dict[str, dict]:
    """Loss on every held-out window, for every loop, from one forward pass per batch."""
    folder = Path(data_dir) / "val_clean"
    meta = json.loads((folder / "meta.json").read_text())
    was_training = model.training
    model.eval()
    blocks = model.blocks if model.blocks is not None else [model.core]
    states: list[torch.Tensor] = []
    hook = blocks[-1].loop_check.register_forward_hook(lambda _m, _i, out: states.append(out[0]))
    results: dict[str, dict] = {}
    try:
        for src in SOURCES:
            toks = torch.from_numpy(np.load(folder / f"{src}.npy").astype(np.int64))
            n = min(max_windows, (len(toks) - 1) // seq_len)
            x_all = toks[: n * seq_len].view(n, seq_len)
            y_all = toks[1 : n * seq_len + 1].view(n, seq_len)
            rows = []
            for i in range(0, n, batch_size):
                x, y = x_all[i : i + batch_size].to(device), y_all[i : i + batch_size].to(device)
                states.clear()
                with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                    model(x)
                    logits = [model.lm_head(model.final_norm(h)) for h in states]
                rows.append(
                    torch.stack(
                        [
                            F.cross_entropy(lg.float().flatten(0, 1), y.flatten(), reduction="none").view_as(y).mean(1)
                            for lg in logits
                        ],
                        dim=1,
                    ).cpu()
                )
            per_window = torch.cat(rows)
            loops = per_window.mean(0).tolist()
            results[src] = {
                "loss": loops[-1],
                "stderr": float(per_window[:, -1].std() / max(1, n) ** 0.5),
                "ppl": math.exp(min(loops[-1], 20.0)),
                "bits_per_char": loops[-1] * meta[src]["tokens"] / meta[src]["chars"] / math.log(2),
                "loop_losses": loops,
                "windows": n,
            }
    finally:
        hook.remove()
        model.train(was_training)
    return results
