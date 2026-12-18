"""Shared chat prompt encoding with token-budgeted multi-turn history.

Format (matches SFT in ``src/chat_data._encode_chat_turns`` and the v1.0 benchmark):

    <bos>User: u1\nAssistant: a1<eos>\nUser: u2\nAssistant: a2<eos>\n[Context: ...\n]User: msg\nAssistant:

History is filled newest-first and kept contiguous: a turn is included only if it and every newer turn fit in
``max_seq_len - reserve_tokens``. Older turns are dropped first; the current message is never dropped.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .tokenizer import SimpleTokenizer


@dataclass
class PromptInfo:
    ids: list[int]
    turns_total: int
    turns_kept: int
    truncated: bool = False  # current message/context alone did not fit and was cut from the left
    budget: int = 0
    dropped_turns: list[int] = field(default_factory=list)


def _encode_turn(tok: SimpleTokenizer, user: str, assistant: str) -> list[int]:
    ids = tok.encode(f"User: {user}\nAssistant: {assistant}", add_bos=False, add_eos=False)
    ids.append(tok.eos_id)
    ids.extend(tok.encode("\n", add_bos=False, add_eos=False))
    return ids


def encode_chat_prompt(
    tok: SimpleTokenizer,
    user_msg: str,
    max_seq_len: int,
    context: str | None = None,
    history: list[tuple[str, str]] | None = None,
    reserve_tokens: int = 64,
    max_history_turns: int | None = None,
) -> PromptInfo:
    """Encode a prompt keeping as many recent history turns as fit.

    ``reserve_tokens`` is left free for the reply (use the generation ``max_new_tokens``), so the model never
    slides its window over the start of the prompt while generating. It is capped at half of ``max_seq_len``.
    The returned ``ids`` are always at most ``max_seq_len`` long. ``max_history_turns`` optionally caps the
    number of turns (None = budget only).
    """
    history = history or []
    tail: list[int] = []
    if context:
        tail.extend(tok.encode(f"Context: {context.strip()}\n", add_bos=False, add_eos=False))
    tail.extend(tok.encode(f"User: {user_msg.strip()}\nAssistant:", add_bos=False, add_eos=False))

    # Never let the reply reservation eat more than half the window (e.g. --max-new-tokens 128 on a 128-token
    # model): the prompt always keeps >= half, and generate() slides its window if the reply runs longer.
    reserve = max(0, min(reserve_tokens, max_seq_len // 2))
    budget = max(2, max_seq_len - reserve)
    room = budget - 1 - len(tail)  # 1 for <bos>

    candidates = history if max_history_turns is None else history[-max_history_turns:] if max_history_turns > 0 else []
    kept: list[list[int]] = []
    for user, assistant in reversed(candidates):
        enc = _encode_turn(tok, user, assistant)
        if len(enc) > room:
            break
        kept.append(enc)
        room -= len(enc)
    kept.reverse()

    ids = [tok.bos_id]
    for enc in kept:
        ids.extend(enc)
    ids.extend(tail)

    truncated = False
    if len(ids) > budget:
        # Current message (+context) alone exceeds the budget: keep <bos> + the most recent tokens.
        keep = budget - 1  # >= 1, so the slice below never degenerates to ids[-0:] (= everything)
        ids = [tok.bos_id] + ids[len(ids) - keep :]
        truncated = True

    n_kept = len(kept)
    return PromptInfo(
        ids=ids,
        turns_total=len(history),
        turns_kept=n_kept,
        truncated=truncated,
        budget=budget,
        dropped_turns=list(range(len(history) - n_kept)),
    )
