"""Interactive terminal chat CLI for LittleBitRecursiveLM."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from src.device import device_name, get_device
from src.model import LittleBitRecursiveConfig, LittleBitRecursiveLM
from src.prompting import encode_chat_prompt
from src.tokenizer import SimpleTokenizer
from src.web_search import extract_search_query, fetch_web_context


def _encode_history_and_prompt(
    history: list[tuple[str, str]],
    user_msg: str,
    tok: SimpleTokenizer,
    max_seq_len: int,
    context: str | None = None,
    reserve_tokens: int = 64,
    max_history_turns: int | None = None,
    show_history: bool = False,
) -> list[int]:
    """Encode as many recent turns as fit in ``max_seq_len - reserve_tokens``, plus optional Context and prompt."""
    info = encode_chat_prompt(
        tok,
        user_msg,
        max_seq_len,
        context=context,
        history=history,
        reserve_tokens=reserve_tokens,
        max_history_turns=max_history_turns,
    )
    if show_history:
        trunc = " | current message TRUNCATED" if info.truncated else ""
        print(
            f"  [history] kept {info.turns_kept}/{info.turns_total} turns, "
            f"prompt {len(info.ids)}/{info.budget} tokens{trunc}"
        )
    return info.ids


def _generate_reply(
    model: LittleBitRecursiveLM,
    tok: SimpleTokenizer,
    prompt_ids_list: list[int],
    device: torch.device,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    repetition_penalty: float,
    show_loops: bool,
) -> str:
    prompt_ids = torch.tensor([prompt_ids_list], dtype=torch.long, device=device)

    if show_loops:
        with torch.no_grad():
            _, _, metrics = model(prompt_ids, return_metrics=True)
        for m in metrics:
            print(
                f"  [loop {int(m['step'])}] norm_ratio={m['norm_ratio']:.3f}, "
                f"cos_sim={m['cosine_sim']:.3f}"
            )

    out_ids = model.generate(
        prompt_ids,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        repetition_penalty=repetition_penalty,
        eos_token_id=tok.eos_id,
    )
    gen_only = out_ids[0, prompt_ids.shape[1] :].tolist()
    reply = tok.decode_preserving_tools(gen_only)
    if "\nUser:" in reply:
        reply = reply.split("\nUser:", 1)[0]
    return reply.strip()


def _respond_turn(
    model: LittleBitRecursiveLM,
    tok: SimpleTokenizer,
    history: list[tuple[str, str]],
    user_msg: str,
    device: torch.device,
    args: argparse.Namespace,
    context: str | None = None,
    force_search_query: str | None = None,
) -> str:
    """Generate a reply, optionally executing <|search|>...<|/search|> or forced /search lookups."""
    active_context = context
    if force_search_query is not None:
        print(f'  [web-search] Searching: "{force_search_query}"...')
        res = fetch_web_context(force_search_query, max_chars=args.search_max_chars)
        if res.ok:
            print(f"  [web-search] {res.source} ({len(res.context)} chars)")
            if args.show_search_context:
                print(f"  [web-context] {res.context}")
            active_context = res.context
        else:
            print(f"  [web-search] Lookup failed ({res.error}); answering without context.")

    # Grounded context was only trained single-turn, so history is dropped while a context is active.
    p_ids = _encode_history_and_prompt(
        [] if active_context else history,
        user_msg,
        tok,
        model.config.max_seq_len,
        context=active_context,
        reserve_tokens=args.max_new_tokens,
        max_history_turns=args.max_history_turns,
        show_history=args.show_history,
    )
    reply = _generate_reply(
        model,
        tok,
        p_ids,
        device,
        args.max_new_tokens,
        args.temperature,
        args.top_k,
        args.repetition_penalty,
        args.show_loops,
    )

    if args.web_search and active_context is None:
        query = extract_search_query(reply)
        if query:
            print(f'  [web-search] LittleBit requested: "{query}"')
            res = fetch_web_context(query, max_chars=args.search_max_chars)
            if res.ok:
                print(f"  [web-search] {res.source} ({len(res.context)} chars)")
                if args.show_search_context:
                    print(f"  [web-context] {res.context}")
                p_ids2 = _encode_history_and_prompt(
                    [],
                    user_msg,
                    tok,
                    model.config.max_seq_len,
                    context=res.context,
                    reserve_tokens=args.max_new_tokens,
                    show_history=args.show_history,
                )
                reply = _generate_reply(
                    model,
                    tok,
                    p_ids2,
                    device,
                    args.max_new_tokens,
                    args.temperature,
                    args.top_k,
                    args.repetition_penalty,
                    args.show_loops,
                )
            else:
                print(f"  [web-search] Lookup failed ({res.error}).")

    return reply


def main() -> None:
    parser = argparse.ArgumentParser(description="Chat with LittleBitRecursiveLM")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("checkpoints_v2/littlebit_chat/checkpoint.pt"),
    )
    parser.add_argument("--tokenizer", type=Path, default=Path("data/tokenizer.json"))
    parser.add_argument("--message", type=str, default=None, help="Single-turn message")
    parser.add_argument("--context", type=str, default=None, help="Optional grounded context")
    parser.add_argument(
        "--multi-turn",
        nargs="+",
        default=None,
        help="Run a scripted multi-turn conversation",
    )
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.35)
    parser.add_argument("--top-k", type=int, default=15)
    parser.add_argument("--repetition-penalty", type=float, default=1.15)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--show-loops", action="store_true")
    parser.add_argument(
        "--max-history-turns",
        type=int,
        default=None,
        help="Cap on remembered turns (default: as many as fit in max_seq_len - max_new_tokens; 0 = no memory)",
    )
    parser.add_argument(
        "--show-history",
        action="store_true",
        help="Print how many past turns fit into each prompt",
    )
    parser.add_argument(
        "--web-search",
        action="store_true",
        help="Automatically run live DuckDuckGo/Wikipedia search when LittleBit emits <|search|>...<|/search|>",
    )
    parser.add_argument(
        "--search-max-chars",
        type=int,
        default=700,
        help="Max characters of fetched web context injected into the prompt",
    )
    parser.add_argument(
        "--show-search-context",
        action="store_true",
        help="Print the fetched web snippet before LittleBit's grounded answer",
    )
    args = parser.parse_args()

    device = get_device(args.device)
    tok = SimpleTokenizer.from_file(args.tokenizer)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = LittleBitRecursiveConfig(**ckpt["config"])

    model = LittleBitRecursiveLM(config)
    model.load_state_dict(ckpt["state_dict"])
    model = model.to(device)
    model.eval()
    ws_note = " | web-search=ON" if args.web_search else ""
    print(f"Loaded {args.checkpoint} on {device_name(device)}{ws_note}")

    if args.message is not None:
        print(f"User: {args.message}")
        reply = _respond_turn(model, tok, [], args.message, device, args, context=args.context)
        print(f"Assistant: {reply}")
        return

    if args.multi_turn is not None:
        history: list[tuple[str, str]] = []
        for user_msg in args.multi_turn:
            print(f"You: {user_msg}")
            reply = _respond_turn(model, tok, history, user_msg, device, args)
            print(f"LittleBit: {reply}\n")
            history.append((user_msg, reply))
        return

    history: list[tuple[str, str]] = []
    if args.web_search:
        print("Live web search enabled! Tip: type '/search <question>' to force a web lookup, or 'quit' to stop.\n")
    else:
        print("Type 'quit' or 'exit' to stop (or '/search <question>' to run a one-off web lookup).\n")
    while True:
        try:
            user_msg = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user_msg:
            continue
        if user_msg.lower() in {"quit", "exit"}:
            break

        force_q: str | None = None
        prompt_msg = user_msg
        if user_msg.lower().startswith("/search "):
            prompt_msg = user_msg[8:].strip()
            force_q = prompt_msg
            if not prompt_msg:
                continue

        reply = _respond_turn(
            model,
            tok,
            history,
            prompt_msg,
            device,
            args,
            force_search_query=force_q,
        )
        print(f"LittleBit: {reply}\n")
        history.append((prompt_msg, reply))


if __name__ == "__main__":
    main()
