"""Interactive/CLI text generation and loop-drift inspection script."""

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
from src.tokenizer import SimpleTokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate text from a LittleBitRecursiveLM checkpoint")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, default=Path("data/tokenizer.json"))
    parser.add_argument("--prompt", type=str, default="Once upon a time, a little")
    parser.add_argument("--max-new-tokens", type=int, default=80)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--show-loops", action="store_true")
    args = parser.parse_args()

    device = get_device(args.device)
    tok = SimpleTokenizer.from_file(args.tokenizer)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = LittleBitRecursiveConfig(**ckpt["config"])

    model = LittleBitRecursiveLM(config)
    model.load_state_dict(ckpt["state_dict"])
    model = model.to(device)
    model.eval()

    prompt_ids = torch.tensor(
        [tok.encode(args.prompt, add_bos=True)], dtype=torch.long, device=device
    )

    if args.show_loops:
        with torch.no_grad():
            _, _, metrics = model(prompt_ids, return_metrics=True)
        print(f"Device: {device_name(device)}")
        for m in metrics:
            print(
                f"  loop {int(m['step'])}: norm_in={m['norm_in']:.3f} -> "
                f"norm_out={m['norm_out']:.3f} (ratio={m['norm_ratio']:.3f}, "
                f"cos_sim={m['cosine_sim']:.3f})"
            )

    out_ids = model.generate(
        prompt_ids,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        eos_token_id=tok.eos_id,
    )
    print("\n--- Generated ---")
    print(tok.decode(out_ids[0].tolist(), skip_special_tokens=True))


if __name__ == "__main__":
    main()
