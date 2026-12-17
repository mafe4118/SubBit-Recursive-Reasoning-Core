"""Compact English Byte-Level BPE tokenizer wrapper."""

from __future__ import annotations

from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

PAD_TOKEN = "<|pad|>"
BOS_TOKEN = "<|bos|>"
EOS_TOKEN = "<|eos|>"
CTX_START = "<|context|>"
CTX_END = "<|/context|>"
SEARCH_START = "<|search|>"
SEARCH_END = "<|/search|>"
SPECIAL_TOKENS = [PAD_TOKEN, BOS_TOKEN, EOS_TOKEN]
TOOL_SPECIAL_TOKENS = [CTX_START, CTX_END, SEARCH_START, SEARCH_END]


def train_bpe_tokenizer(
    text_path: Path,
    save_path: Path,
    vocab_size: int = 4096,
    extra_special_tokens: list[str] | None = None,
) -> Tokenizer:
    """Train a compact Byte-Level BPE tokenizer on a text corpus and save to disk."""
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()

    tokens = list(SPECIAL_TOKENS)
    if extra_special_tokens:
        for t in extra_special_tokens:
            if t not in tokens:
                tokens.append(t)

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=tokens,
        show_progress=False,
    )
    tokenizer.train([str(text_path)], trainer=trainer)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(save_path))
    return tokenizer


def load_tokenizer(path: Path) -> Tokenizer:
    """Load a saved HuggingFace tokenizers JSON file."""
    return Tokenizer.from_file(str(path))


class SimpleTokenizer:
    """Lightweight encode/decode wrapper around a trained BPE Tokenizer."""

    def __init__(self, tokenizer: Tokenizer) -> None:
        self._tok = tokenizer
        self.pad_id: int = self._tok.token_to_id(PAD_TOKEN)
        self.bos_id: int = self._tok.token_to_id(BOS_TOKEN)
        self.eos_id: int = self._tok.token_to_id(EOS_TOKEN)

    @classmethod
    def from_file(cls, path: Path) -> SimpleTokenizer:
        return cls(load_tokenizer(path))

    @property
    def vocab_size(self) -> int:
        return self._tok.get_vocab_size()

    def encode(
        self,
        text: str,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> list[int]:
        ids = self._tok.encode(text).ids
        if add_bos:
            ids = [self.bos_id] + ids
        if add_eos:
            ids = ids + [self.eos_id]
        return ids

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return self._tok.decode(ids, skip_special_tokens=skip_special_tokens)

    def decode_preserving_tools(self, ids: list[int]) -> str:
        """Decode ids up to first EOS, stripping pad/bos/eos while keeping tool/context tags."""
        if self.eos_id in ids:
            ids = ids[: ids.index(self.eos_id)]
        strip_ids = {self.pad_id, self.bos_id, self.eos_id}
        filtered = [int(i) for i in ids if int(i) not in strip_ids]
        return self._tok.decode(filtered, skip_special_tokens=False)
