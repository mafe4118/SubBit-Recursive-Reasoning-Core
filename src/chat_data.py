"""Conversational SFT dataset preparation and batch sampler."""

from __future__ import annotations

import random
from pathlib import Path

import torch

from .tokenizer import SimpleTokenizer

CORE_CHAT_EXAMPLES: list[tuple[str, str]] = [
    ("Hello!", "Hello! How can I help you today?"),
    ("Hi!", "Hi there! What would you like to talk about?"),
    ("Hey there!", "Hey! How is your day going?"),
    ("Good morning!", "Good morning! I hope you have a great day ahead."),
    ("Good evening!", "Good evening! How can I assist you tonight?"),
    ("How are you today?", "I am doing well, thank you for asking! How are you?"),
    ("How are you?", "I am doing great! What can I help you with today?"),
    ("Who are you?", "I am a tiny recursive LittleBit language model trained from scratch."),
    ("What is your name?", "You can call me LittleBit! I am a tiny English assistant."),
    ("What can you do?", "I can chat with you, answer simple questions, and tell short stories."),
    ("Thank you!", "You are very welcome! Let me know if you need anything else."),
    ("Thanks for your help.", "Happy to help! Feel free to ask another question."),
    ("Goodbye!", "Goodbye! Have a wonderful day."),
    ("See you later!", "See you later! Take care."),
    ("I am feeling happy today.", "That is wonderful to hear! What made your day so good?"),
    ("I am feeling a little tired.", "I hope you get some good rest soon. Take it easy!"),
    ("Can you help me?", "Of course! Tell me what you need help with."),
    ("Tell me a short story about a dog.", "Once upon a time, a friendly little dog named Max found a red ball in the park and played happily until sunset."),
    ("Tell me a short story.", "Once there was a curious cat who loved watching the stars from the garden every night."),
    ("What is two plus two?", "Two plus two is four."),
    ("What is five plus three?", "Five plus three is eight."),
    ("What color is the sky?", "On a clear day, the sky is blue."),
    ("What is the opposite of hot?", "The opposite of hot is cold."),
    ("Name three animals.", "Three animals are a dog, a cat, and a bird."),
    ("Name three colors.", "Three colors are red, blue, and green."),
    ("Why is reading good?", "Reading helps you learn new words, ideas, and stories."),
    ("Explain what rain is simply.", "Rain is water that falls from clouds in the sky when they get heavy."),
    ("Explain what the sun is.", "The sun is a bright star that gives Earth light and warmth."),
    ("Do you like stories?", "Yes, I love stories! Would you like to hear one?"),
    ("Yes, please!", "A little bird learned to fly high above the tall green trees and sang a happy song."),
    ("hello", "Hello! How can I help you today?"),
    ("hi", "Hi! Nice to talk with you. What is on your mind?"),
    ("hey", "Hey there! How are you doing today?"),
    ("what are you", "I am LittleBit, a tiny recursive language model trained from scratch to chat in English."),
    ("who are you", "I am LittleBit, a tiny English-speaking AI assistant."),
    ("what is 1+1", "1+1 is 2."),
    ("what is 1 + 1", "1 + 1 equals 2."),
    ("what is 2+2", "2+2 is 4."),
    ("what is 3+4", "3+4 is 7."),
    ("what is 5+5", "5+5 is 10."),
    ("how are you", "I am doing great, thanks for asking! How are you?"),
    ("can you help me", "Yes, of course! Tell me what you need help with."),
    ("tell me a joke", "Why did the computer go to sleep? Because it had a hard drive!"),
    ("thank you", "You are welcome! Let me know if you need anything else."),
    ("bye", "Goodbye! Have a great day."),
]


def _encode_pair(
    user_msg: str,
    assistant_msg: str,
    tok: SimpleTokenizer,
    max_seq_len: int,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    prompt = f"User: {user_msg.strip()}\nAssistant:"
    response = f" {assistant_msg.strip()}"

    prompt_ids = [tok.bos_id] + tok.encode(prompt, add_bos=False, add_eos=False)
    resp_ids = tok.encode(response, add_bos=False, add_eos=False) + [tok.eos_id]

    full_ids = prompt_ids + resp_ids
    if len(full_ids) > max_seq_len or len(resp_ids) < 2:
        return None

    # Shift by 1 for next-token prediction: input = full[:-1], target = full[1:]
    # Mask prompt tokens (including the last prompt token predicting first response token?
    # No: position len(prompt_ids)-1 predicts resp_ids[0], so only indices < len(prompt_ids)-1 are masked!)
    inp = torch.tensor(full_ids[:-1], dtype=torch.long)
    tgt = torch.tensor(full_ids[1:], dtype=torch.long)
    tgt[: len(prompt_ids) - 1] = -100
    return inp, tgt


def prepare_chat_dataset(
    data_dir: Path,
    tok_path: Path,
    max_dolly: int = 8000,
    max_seq_len: int = 128,
    seed: int = 42,
) -> dict[str, Path]:
    """Prepare conversational SFT train/val .pt files from Dolly-15k + CORE_CHAT_EXAMPLES."""
    data_dir = Path(data_dir)
    train_pt = data_dir / "chat_train.pt"
    val_pt = data_dir / "chat_val.pt"
    if train_pt.exists() and val_pt.exists():
        return {"train": train_pt, "val": val_pt}

    from datasets import load_dataset

    tok = SimpleTokenizer.from_file(tok_path)
    pairs: list[tuple[str, str]] = []

    ds = load_dataset("databricks/databricks-dolly-15k", split="train", streaming=True)
    scanned = 0
    for row in ds:
        scanned += 1
        ctx = (row.get("context") or "").strip()
        inst = (row.get("instruction") or "").strip()
        resp = (row.get("response") or "").strip()
        if ctx or not inst or not resp:
            continue
        if _encode_pair(inst, resp, tok, max_seq_len=min(120, max_seq_len)) is not None:
            pairs.append((inst, resp))
        if scanned >= max_dolly:
            break

    # Upsample core conversational turns 10x so greetings & basic chat are well represented
    for _ in range(10):
        pairs.extend(CORE_CHAT_EXAMPLES)

    encoded: list[tuple[torch.Tensor, torch.Tensor]] = []
    for u, a in pairs:
        item = _encode_pair(u, a, tok, max_seq_len=max_seq_len)
        if item is not None:
            encoded.append(item)

    rng = random.Random(seed)
    rng.shuffle(encoded)

    n_val = max(32, int(len(encoded) * 0.05))
    val_data = encoded[:n_val]
    train_data = encoded[n_val:]

    data_dir.mkdir(parents=True, exist_ok=True)
    torch.save(train_data, train_pt)
    torch.save(val_data, val_pt)
    return {"train": train_pt, "val": val_pt}


def _encode_chat_turns(
    turns: list[tuple[str, str]],
    tok: SimpleTokenizer,
    max_seq_len: int,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Encode a 1-turn or 2-turn conversation, masking loss on all User: tokens."""
    input_ids: list[int] = [tok.bos_id]
    target_ids: list[int] = []

    for user_msg, assistant_msg in turns:
        prompt = f"User: {user_msg.strip()}\nAssistant:"
        resp = f" {assistant_msg.strip()}"
        p_ids = tok.encode(prompt, add_bos=False, add_eos=False)
        r_ids = tok.encode(resp, add_bos=False, add_eos=False) + [tok.eos_id]

        # All prompt tokens are masked (-100) in targets except we still need alignment
        input_ids.extend(p_ids)
        target_ids.extend([-100] * len(p_ids))
        input_ids.extend(r_ids)
        target_ids.extend(r_ids)
        if len(turns) > 1:
            nl = tok.encode("\n", add_bos=False, add_eos=False)
            input_ids.extend(nl)
            target_ids.extend([-100] * len(nl))

    if len(input_ids) > max_seq_len or len(input_ids) < 4:
        return None

    # Shift: input = input_ids[:-1], target = ([-100] + target_ids)[1:] -> i.e. target_ids aligned to next token
    full_tgt = [-100] + target_ids
    inp = torch.tensor(input_ids[:-1], dtype=torch.long)
    tgt = torch.tensor(full_tgt[1:], dtype=torch.long)
    if (tgt != -100).sum().item() < 2:
        return None
    return inp, tgt


def prepare_v3_corpus_and_chat(
    data_dir: Path,
    vocab_size: int = 4096,
    max_seq_len: int = 160,
    train_stories: int = 20000,
    val_stories: int = 1000,
    max_smoltalk: int = 3000,
    seed: int = 42,
) -> dict[str, Path]:
    """Prepare chat-aware BPE tokenizer, mixed pretraining tokens, and SmolTalk SFT pairs."""
    import numpy as np
    from datasets import load_dataset

    from .data import _write_stories_split
    from .tokenizer import train_bpe_tokenizer

    data_dir = Path(data_dir)
    tok_path = data_dir / "tokenizer.json"
    train_npy = data_dir / "train_tokens.npy"
    val_npy = data_dir / "val_tokens.npy"
    chat_train_pt = data_dir / "chat_train.pt"
    chat_val_pt = data_dir / "chat_val.pt"

    if (
        tok_path.exists()
        and train_npy.exists()
        and val_npy.exists()
        and chat_train_pt.exists()
        and chat_val_pt.exists()
    ):
        return {
            "tokenizer": tok_path,
            "train_tokens": train_npy,
            "val_tokens": val_npy,
            "chat_train": chat_train_pt,
            "chat_val": chat_val_pt,
        }

    data_dir.mkdir(parents=True, exist_ok=True)

    # Reuse TinyStories text if already downloaded in data/
    shared_train_txt = Path("data/tinystories_train.txt")
    shared_val_txt = Path("data/tinystories_val.txt")
    v3_train_txt = data_dir / "tinystories_train.txt"
    v3_val_txt = data_dir / "tinystories_val.txt"

    if shared_train_txt.exists():
        train_stories_list = shared_train_txt.read_text(encoding="utf-8").split("\n\n")
    elif v3_train_txt.exists():
        train_stories_list = v3_train_txt.read_text(encoding="utf-8").split("\n\n")
    else:
        train_stories_list = _write_stories_split("train", train_stories, v3_train_txt)

    if shared_val_txt.exists():
        val_stories_list = shared_val_txt.read_text(encoding="utf-8").split("\n\n")
    elif v3_val_txt.exists():
        val_stories_list = v3_val_txt.read_text(encoding="utf-8").split("\n\n")
    else:
        val_stories_list = _write_stories_split("validation", val_stories, v3_val_txt)

    # Stream HuggingFaceTB/smoltalk everyday-conversations
    ds = load_dataset(
        "HuggingFaceTB/smoltalk", "everyday-conversations", split="train", streaming=True
    )
    smol_convos: list[list[tuple[str, str]]] = []
    smol_texts: list[str] = []

    for i, row in enumerate(ds):
        if i >= max_smoltalk:
            break
        msgs = row.get("messages") or []
        turns: list[tuple[str, str]] = []
        j = 0
        while j + 1 < len(msgs):
            if msgs[j].get("role") == "user" and msgs[j + 1].get("role") == "assistant":
                u = (msgs[j].get("content") or "").strip()
                a = (msgs[j + 1].get("content") or "").strip()
                if u and a:
                    turns.append((u, a))
                j += 2
            else:
                j += 1
        if turns:
            smol_convos.append(turns)
            formatted = "\n".join(f"User: {u}\nAssistant: {a}" for u, a in turns)
            smol_texts.append(formatted)

    # Train chat-aware BPE tokenizer on TinyStories + SmolTalk + CORE_CHAT_EXAMPLES
    combined_txt = data_dir / "tokenizer_corpus.txt"
    core_texts = [f"User: {u}\nAssistant: {a}" for u, a in CORE_CHAT_EXAMPLES] * 10
    combined_txt.write_text(
        "\n\n".join(train_stories_list + smol_texts + core_texts), encoding="utf-8"
    )
    if not tok_path.exists():
        train_bpe_tokenizer(combined_txt, tok_path, vocab_size=vocab_size)
    tok = SimpleTokenizer.from_file(tok_path)

    # Build Stage 1 mixed pretraining tokens
    rng = random.Random(seed)
    pretrain_blocks = list(train_stories_list) + smol_texts * 3 + core_texts
    rng.shuffle(pretrain_blocks)
    train_ids: list[int] = []
    for b in pretrain_blocks:
        train_ids.append(tok.bos_id)
        train_ids.extend(tok.encode(b, add_bos=False, add_eos=False))
        train_ids.append(tok.eos_id)
    np.save(train_npy, np.asarray(train_ids, dtype=np.uint16))

    val_ids: list[int] = []
    for b in val_stories_list:
        val_ids.append(tok.bos_id)
        val_ids.extend(tok.encode(b, add_bos=False, add_eos=False))
        val_ids.append(tok.eos_id)
    np.save(val_npy, np.asarray(val_ids, dtype=np.uint16))

    # Build Stage 2 SFT pairs (1-turn + 2-turn windows from SmolTalk + 15x CORE_CHAT_EXAMPLES)
    encoded_chat: list[tuple[torch.Tensor, torch.Tensor]] = []
    for turns in smol_convos:
        for k in range(len(turns)):
            one = _encode_chat_turns([turns[k]], tok, max_seq_len=max_seq_len)
            if one is not None:
                encoded_chat.append(one)
            if k + 1 < len(turns):
                two = _encode_chat_turns([turns[k], turns[k + 1]], tok, max_seq_len=max_seq_len)
                if two is not None:
                    encoded_chat.append(two)

    for _ in range(15):
        for u, a in CORE_CHAT_EXAMPLES:
            item = _encode_chat_turns([(u, a)], tok, max_seq_len=max_seq_len)
            if item is not None:
                encoded_chat.append(item)

    rng.shuffle(encoded_chat)
    n_val = max(64, int(len(encoded_chat) * 0.05))
    torch.save(encoded_chat[:n_val], chat_val_pt)
    torch.save(encoded_chat[n_val:], chat_train_pt)

    return {
        "tokenizer": tok_path,
        "train_tokens": train_npy,
        "val_tokens": val_npy,
        "chat_train": chat_train_pt,
        "chat_val": chat_val_pt,
    }


def _generate_arithmetic_pairs(seed: int = 42, target_count: int = 3000) -> list[tuple[str, str]]:
    rng = random.Random(seed)
    pairs: list[tuple[str, str]] = []

    for a in range(21):
        for b in range(21):
            ans = a + b
            q_templates = [
                f"what is {a}+{b}",
                f"what is {a} + {b}?",
                f"calculate {a} plus {b}",
            ]
            a_templates = [f"{a} + {b} is {ans}.", f"The answer is {ans}."]
            pairs.append((rng.choice(q_templates), rng.choice(a_templates)))

            if a >= b:
                sub = a - b
                q_sub = rng.choice([f"what is {a}-{b}", f"what is {a} - {b}?", f"calculate {a} minus {b}"])
                a_sub = rng.choice([f"{a} - {b} is {sub}.", f"The answer is {sub}."])
                pairs.append((q_sub, a_sub))

    for a in range(1, 11):
        for b in range(1, 11):
            prod = a * b
            q_mul = rng.choice([f"what is {a}*{b}", f"what is {a} times {b}?"])
            pairs.append((q_mul, f"{a} times {b} is {prod}."))

    # Add selected larger additions up to 50
    for _ in range(400):
        a = rng.randint(10, 50)
        b = rng.randint(10, 50)
        pairs.append((f"what is {a} + {b}?", f"{a} + {b} is {a + b}."))

    rng.shuffle(pairs)
    return pairs[:target_count]


def prepare_v4_chat_dataset(
    data_dir: Path,
    tok_path: Path,
    max_seq_len: int = 160,
    seed: int = 42,
) -> dict[str, Path]:
    """Build balanced v4 SFT dataset: SmolTalk + Alpaca + Arithmetic + Core Chat."""
    from datasets import load_dataset

    data_dir = Path(data_dir)
    train_pt = data_dir / "chat_train.pt"
    val_pt = data_dir / "chat_val.pt"
    if train_pt.exists() and val_pt.exists():
        return {"train": train_pt, "val": val_pt}

    tok = SimpleTokenizer.from_file(tok_path)
    encoded_chat: list[tuple[torch.Tensor, torch.Tensor]] = []

    # 1. SmolTalk everyday-conversations (up to 1500 convos / 5000 windows)
    smol_count = 0
    ds_smol = load_dataset(
        "HuggingFaceTB/smoltalk", "everyday-conversations", split="train", streaming=True
    )
    for i, row in enumerate(ds_smol):
        if i >= 1500 or smol_count >= 5000:
            break
        msgs = row.get("messages") or []
        turns: list[tuple[str, str]] = []
        j = 0
        while j + 1 < len(msgs):
            if msgs[j].get("role") == "user" and msgs[j + 1].get("role") == "assistant":
                u = (msgs[j].get("content") or "").strip()
                a = (msgs[j + 1].get("content") or "").strip()
                if u and a:
                    turns.append((u, a))
                j += 2
            else:
                j += 1
        for k in range(len(turns)):
            one = _encode_chat_turns([turns[k]], tok, max_seq_len=max_seq_len)
            if one is not None:
                encoded_chat.append(one)
                smol_count += 1
            if k + 1 < len(turns) and smol_count < 5000:
                two = _encode_chat_turns([turns[k], turns[k + 1]], tok, max_seq_len=max_seq_len)
                if two is not None:
                    encoded_chat.append(two)
                    smol_count += 1

    # 2. Concise tatsu-lab/alpaca QA (up to 2000 short pairs, fallback safely on error)
    try:
        alpaca_count = 0
        ds_alp = load_dataset("tatsu-lab/alpaca", split="train", streaming=True)
        for i, row in enumerate(ds_alp):
            if i >= 15000 or alpaca_count >= 2000:
                break
            ctx = (row.get("input") or "").strip()
            inst = (row.get("instruction") or "").strip()
            out = (row.get("output") or "").strip()
            if ctx or not inst or not out:
                continue
            item = _encode_chat_turns([(inst, out)], tok, max_seq_len=min(140, max_seq_len))
            if item is not None:
                encoded_chat.append(item)
                alpaca_count += 1
    except Exception as exc:
        print(f"Warning: skipping Alpaca stream ({exc})")

    # 3. Synthetic arithmetic (~3000 pairs)
    for u, a in _generate_arithmetic_pairs(seed=seed, target_count=3000):
        item = _encode_chat_turns([(u, a)], tok, max_seq_len=max_seq_len)
        if item is not None:
            encoded_chat.append(item)

    # 4. Core single-turn & multi-turn chat (upsampled 20x)
    for _ in range(20):
        for u, a in CORE_CHAT_EXAMPLES:
            item = _encode_chat_turns([(u, a)], tok, max_seq_len=max_seq_len)
            if item is not None:
                encoded_chat.append(item)
        for turns in CORE_MULTI_TURN_EXAMPLES:
            item = _encode_chat_turns(turns, tok, max_seq_len=max_seq_len)
            if item is not None:
                encoded_chat.append(item)

    rng = random.Random(seed)
    rng.shuffle(encoded_chat)
    n_val = max(64, int(len(encoded_chat) * 0.05))
    data_dir.mkdir(parents=True, exist_ok=True)
    torch.save(encoded_chat[:n_val], val_pt)
    torch.save(encoded_chat[n_val:], train_pt)
    return {"train": train_pt, "val": val_pt}


def _lead_sentences(text: str, max_chars: int = 350) -> str:
    """Extract the first 1-2 clean sentences of a Wikipedia article."""
    clean = " ".join(text.strip().split())
    parts = clean.split(". ")
    out = parts[0].strip()
    if len(parts) > 1 and len(out) < 120:
        cand = f"{out}. {parts[1].strip()}"
        if len(cand) <= max_chars:
            out = cand
    if not out.endswith("."):
        out += "."
    return out


def prepare_v6_concept_corpus_and_chat(
    data_dir: Path,
    vocab_size: int = 8192,
    max_seq_len: int = 160,
    max_wiki: int = 40000,
    max_edu: int = 12000,
    max_smoltalk: int = 2500,
    seed: int = 42,
) -> dict[str, Path]:
    """Build 8192-vocab BPE, concept-rich pretraining tokens, and holdout-clean SFT."""
    import numpy as np
    from datasets import load_dataset

    from .tokenizer import train_bpe_tokenizer

    data_dir = Path(data_dir)
    tok_path = data_dir / "tokenizer.json"
    train_npy = data_dir / "train_tokens.npy"
    val_npy = data_dir / "val_tokens.npy"
    chat_train_pt = data_dir / "chat_train.pt"
    chat_val_pt = data_dir / "chat_val.pt"

    if (
        tok_path.exists()
        and train_npy.exists()
        and val_npy.exists()
        and chat_train_pt.exists()
        and chat_val_pt.exists()
    ):
        return {
            "tokenizer": tok_path,
            "train_tokens": train_npy,
            "val_tokens": val_npy,
            "chat_train": chat_train_pt,
            "chat_val": chat_val_pt,
        }

    data_dir.mkdir(parents=True, exist_ok=True)
    held_out_titles = {
        "game",
        "computer",
        "music",
        "library",
        "gravity",
        "volcano",
        "photosynthesis",
        "river",
    }
    held_out_prompts = {
        "good afternoon, how is it going?",
        "describe yourself in one short sentence.",
        "what can i do on a rainy day?",
        "why is it good to drink water?",
        "tell me something nice about dogs.",
        "i feel a bit stressed today, any advice?",
        "what makes a good friend?",
        "can you greet me politely?",
        "what is a game?",
        "what is a computer?",
        "what is music?",
        "what is a library?",
        "what is gravity?",
        "what is a volcano?",
        "what is photosynthesis?",
        "what is a river?",
    }

    # 1. Simple English Wikipedia
    wiki_pretrain: list[str] = []
    wiki_qa: list[tuple[str, str]] = []
    ds_wiki = load_dataset("wikimedia/wikipedia", "20231101.simple", split="train", streaming=True)
    for i, row in enumerate(ds_wiki):
        if i >= max_wiki:
            break
        title = (row.get("title") or "").strip()
        text = (row.get("text") or "").strip()
        if len(text) < 120 or "(disambiguation)" in title.lower():
            continue
        wiki_pretrain.append(text[:1500])
        if (
            len(wiki_qa) < 5000
            and title
            and title.lower() not in held_out_titles
            and "(" not in title
        ):
            lead = _lead_sentences(text)
            if 40 <= len(lead) <= 350:
                wiki_qa.append((f"What is {title}?", lead))

    # 2. FineWeb-Edu
    edu_pretrain: list[str] = []
    ds_edu = load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True)
    for i, row in enumerate(ds_edu):
        if i >= max_edu:
            break
        text = (row.get("text") or "").strip()
        if len(text) >= 120:
            edu_pretrain.append(text[:1500])

    # 3. SmolTalk everyday-conversations
    smol_pretrain: list[str] = []
    smol_convos: list[list[tuple[str, str]]] = []
    ds_smol = load_dataset(
        "HuggingFaceTB/smoltalk", "everyday-conversations", split="train", streaming=True
    )
    for i, row in enumerate(ds_smol):
        if i >= max_smoltalk:
            break
        msgs = row.get("messages") or []
        turns: list[tuple[str, str]] = []
        j = 0
        while j + 1 < len(msgs):
            if msgs[j].get("role") == "user" and msgs[j + 1].get("role") == "assistant":
                u = (msgs[j].get("content") or "").strip()
                a = (msgs[j + 1].get("content") or "").strip()
                if u and a:
                    turns.append((u, a))
                j += 2
            else:
                j += 1
        if turns:
            smol_convos.append(turns)
            smol_pretrain.append("\n".join(f"User: {u}\nAssistant: {a}" for u, a in turns))

    # 4. Train 8192-vocab BPE tokenizer on balanced sample
    tok_corpus = data_dir / "tokenizer_corpus.txt"
    tok_sample = wiki_pretrain[:15000] + edu_pretrain[:8000] + smol_pretrain * 2
    tok_corpus.write_text("\n\n".join(tok_sample), encoding="utf-8")
    if not tok_path.exists():
        train_bpe_tokenizer(tok_corpus, tok_path, vocab_size=vocab_size)
    tok = SimpleTokenizer.from_file(tok_path)

    # 5. Tokenize pretraining arrays
    rng = random.Random(seed)
    all_pretrain = wiki_pretrain + edu_pretrain + smol_pretrain * 2
    rng.shuffle(all_pretrain)
    n_val_docs = max(200, int(len(all_pretrain) * 0.015))
    val_docs = all_pretrain[:n_val_docs]
    train_docs = all_pretrain[n_val_docs:]

    def _tok_docs(docs: list[str]) -> np.ndarray:
        ids: list[int] = []
        for d in docs:
            ids.append(tok.bos_id)
            ids.extend(tok.encode(d, add_bos=False, add_eos=False))
            ids.append(tok.eos_id)
        return np.asarray(ids, dtype=np.uint16)

    np.save(train_npy, _tok_docs(train_docs))
    np.save(val_npy, _tok_docs(val_docs))

    # 6. Build strictly deduplicated, holdout-clean SFT dataset
    seen_pairs: set[tuple[str, ...]] = set()
    encoded_chat: list[tuple[torch.Tensor, torch.Tensor]] = []

    def _try_add(turns: list[tuple[str, str]], max_len: int = max_seq_len) -> bool:
        key = tuple(item for u, a in turns for item in (u.strip().lower(), a.strip().lower()))
        if key in seen_pairs:
            return False
        if any(u.strip().lower() in held_out_prompts for u, _ in turns):
            return False
        enc = _encode_chat_turns(turns, tok, max_seq_len=max_len)
        if enc is None:
            return False
        seen_pairs.add(key)
        encoded_chat.append(enc)
        return True

    smol_added = 0
    for turns in smol_convos:
        for k in range(len(turns)):
            if _try_add([turns[k]]):
                smol_added += 1
            if k + 1 < len(turns) and smol_added < 5000:
                if _try_add([turns[k], turns[k + 1]]):
                    smol_added += 1

    for u, a in wiki_qa:
        _try_add([(u, a)])

    try:
        alp_added = 0
        ds_alp = load_dataset("tatsu-lab/alpaca", split="train", streaming=True)
        for i, row in enumerate(ds_alp):
            if i >= 20000 or alp_added >= 2500:
                break
            ctx = (row.get("input") or "").strip()
            inst = (row.get("instruction") or "").strip()
            out = (row.get("output") or "").strip()
            if ctx or not inst or not out:
                continue
            if _try_add([(inst, out)], max_len=min(140, max_seq_len)):
                alp_added += 1
    except Exception as exc:
        print(f"Warning: skipping Alpaca stream ({exc})")

    for u, a in CORE_CHAT_EXAMPLES:
        _try_add([(u, a)])
    for turns in CORE_MULTI_TURN_EXAMPLES:
        _try_add(turns)

    rng.shuffle(encoded_chat)
    n_val_chat = max(64, int(len(encoded_chat) * 0.05))
    torch.save(encoded_chat[:n_val_chat], chat_val_pt)
    torch.save(encoded_chat[n_val_chat:], chat_train_pt)

    return {
        "tokenizer": tok_path,
        "train_tokens": train_npy,
        "val_tokens": val_npy,
        "chat_train": chat_train_pt,
        "chat_val": chat_val_pt,
    }


def _generate_train_arithmetic_pairs(
    seed: int = 42, target_count: int = 2000
) -> list[tuple[str, str]]:
    """Generate unique arithmetic pairs excluding all (a + b) % 5 == 0 held-out sums."""
    rng = random.Random(seed)
    pairs: list[tuple[str, str]] = []

    for a in range(21):
        for b in range(21):
            ans = a + b
            if ans % 5 != 0:
                q = rng.choice([f"what is {a}+{b}", f"what is {a} + {b}?", f"calculate {a} plus {b}"])
                a_txt = rng.choice([f"{a} + {b} is {ans}.", f"The answer is {ans}."])
                pairs.append((q, a_txt))

            if a >= b:
                sub = a - b
                q_sub = rng.choice(
                    [f"what is {a}-{b}", f"what is {a} - {b}?", f"calculate {a} minus {b}"]
                )
                a_sub = rng.choice([f"{a} - {b} is {sub}.", f"The answer is {sub}."])
                pairs.append((q_sub, a_sub))

    for a in range(1, 11):
        for b in range(1, 11):
            prod = a * b
            q_mul = rng.choice([f"what is {a}*{b}", f"what is {a} times {b}?"])
            pairs.append((q_mul, f"{a} times {b} is {prod}."))

    rng.shuffle(pairs)
    return pairs[:target_count]


def prepare_v5_chat_dataset(
    data_dir: Path,
    tok_path: Path,
    max_seq_len: int = 160,
    seed: int = 42,
) -> dict[str, Path]:
    """Build strictly deduplicated, zero-upsampling, holdout-clean v5 SFT dataset."""
    from datasets import load_dataset

    data_dir = Path(data_dir)
    train_pt = data_dir / "chat_train.pt"
    val_pt = data_dir / "chat_val.pt"
    if train_pt.exists() and val_pt.exists():
        return {"train": train_pt, "val": val_pt}

    held_out_lower = {
        "good afternoon, how is it going?",
        "describe yourself in one short sentence.",
        "what can i do on a rainy day?",
        "why is it good to drink water?",
        "tell me something nice about dogs.",
        "i feel a bit stressed today, any advice?",
        "what makes a good friend?",
        "can you greet me politely?",
    }

    tok = SimpleTokenizer.from_file(tok_path)
    seen_pairs: set[tuple[str, ...]] = set()
    encoded_chat: list[tuple[torch.Tensor, torch.Tensor]] = []

    def _try_add(turns: list[tuple[str, str]], max_len: int = max_seq_len) -> bool:
        key = tuple(item for u, a in turns for item in (u.strip().lower(), a.strip().lower()))
        if key in seen_pairs:
            return False
        if any(u.strip().lower() in held_out_lower for u, _ in turns):
            return False
        enc = _encode_chat_turns(turns, tok, max_seq_len=max_len)
        if enc is None:
            return False
        seen_pairs.add(key)
        encoded_chat.append(enc)
        return True

    # 1. SmolTalk everyday-conversations (up to 2000 convos / 6000 unique windows)
    smol_count = 0
    ds_smol = load_dataset(
        "HuggingFaceTB/smoltalk", "everyday-conversations", split="train", streaming=True
    )
    for i, row in enumerate(ds_smol):
        if i >= 2000 or smol_count >= 6000:
            break
        msgs = row.get("messages") or []
        turns: list[tuple[str, str]] = []
        j = 0
        while j + 1 < len(msgs):
            if msgs[j].get("role") == "user" and msgs[j + 1].get("role") == "assistant":
                u = (msgs[j].get("content") or "").strip()
                a = (msgs[j + 1].get("content") or "").strip()
                if u and a:
                    turns.append((u, a))
                j += 2
            else:
                j += 1
        for k in range(len(turns)):
            if _try_add([turns[k]]):
                smol_count += 1
            if k + 1 < len(turns) and smol_count < 6000:
                if _try_add([turns[k], turns[k + 1]]):
                    smol_count += 1

    # 2. Concise tatsu-lab/alpaca QA (up to 2500 unique short pairs)
    try:
        alpaca_count = 0
        ds_alp = load_dataset("tatsu-lab/alpaca", split="train", streaming=True)
        for i, row in enumerate(ds_alp):
            if i >= 20000 or alpaca_count >= 2500:
                break
            ctx = (row.get("input") or "").strip()
            inst = (row.get("instruction") or "").strip()
            out = (row.get("output") or "").strip()
            if ctx or not inst or not out:
                continue
            if _try_add([(inst, out)], max_len=min(140, max_seq_len)):
                alpaca_count += 1
    except Exception as exc:
        print(f"Warning: skipping Alpaca stream ({exc})")

    # 3. Synthetic train-only arithmetic (~2000 unique pairs, no (a+b)%5==0)
    for u, a in _generate_train_arithmetic_pairs(seed=seed, target_count=2000):
        _try_add([(u, a)])

    # 4. Core chat & multi-turn examples (1x ONLY, zero upsampling)
    for u, a in CORE_CHAT_EXAMPLES:
        _try_add([(u, a)])
    for turns in CORE_MULTI_TURN_EXAMPLES:
        _try_add(turns)

    rng = random.Random(seed)
    rng.shuffle(encoded_chat)
    n_val = max(64, int(len(encoded_chat) * 0.05))
    data_dir.mkdir(parents=True, exist_ok=True)
    torch.save(encoded_chat[:n_val], val_pt)
    torch.save(encoded_chat[n_val:], train_pt)
    return {"train": train_pt, "val": val_pt}


def _encode_grounded_pair(
    context: str,
    user_msg: str,
    assistant_msg: str,
    tok: SimpleTokenizer,
    max_seq_len: int,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    prompt = f"Context: {context.strip()}\nUser: {user_msg.strip()}\nAssistant:"
    resp = f" {assistant_msg.strip()}"
    p_ids = [tok.bos_id] + tok.encode(prompt, add_bos=False, add_eos=False)
    r_ids = tok.encode(resp, add_bos=False, add_eos=False) + [tok.eos_id]
    full_ids = p_ids + r_ids
    if len(full_ids) > max_seq_len or len(r_ids) < 2:
        return None
    inp = torch.tensor(full_ids[:-1], dtype=torch.long)
    tgt = torch.tensor(full_ids[1:], dtype=torch.long)
    tgt[: len(p_ids) - 1] = -100
    return inp, tgt


def prepare_v7_corpus_and_chat(
    data_dir: Path,
    vocab_size: int = 4096,
    max_seq_len: int = 160,
    max_wiki: int = 40000,
    max_edu: int = 10000,
    max_smoltalk: int = 2500,
    seed: int = 42,
) -> dict[str, Path]:
    """Build 4096-vocab BPE, concept-rich pretraining tokens, and grounded + chat SFT."""
    import numpy as np
    from datasets import load_dataset

    from .tokenizer import train_bpe_tokenizer

    data_dir = Path(data_dir)
    tok_path = data_dir / "tokenizer.json"
    train_npy = data_dir / "train_tokens.npy"
    val_npy = data_dir / "val_tokens.npy"
    chat_train_pt = data_dir / "chat_train.pt"
    chat_val_pt = data_dir / "chat_val.pt"

    if (
        tok_path.exists()
        and train_npy.exists()
        and val_npy.exists()
        and chat_train_pt.exists()
        and chat_val_pt.exists()
    ):
        return {
            "tokenizer": tok_path,
            "train_tokens": train_npy,
            "val_tokens": val_npy,
            "chat_train": chat_train_pt,
            "chat_val": chat_val_pt,
        }

    data_dir.mkdir(parents=True, exist_ok=True)
    held_out_titles = {
        "game",
        "video game",
        "computer",
        "music",
        "library",
        "gravity",
        "volcano",
        "photosynthesis",
        "river",
        "united states",
        "united states of america",
        "artificial intelligence",
    }
    held_out_prompts = {
        "good afternoon, how is it going?",
        "describe yourself in one short sentence.",
        "what can i do on a rainy day?",
        "why is it good to drink water?",
        "tell me something nice about dogs.",
        "i feel a bit stressed today, any advice?",
        "what makes a good friend?",
        "can you greet me politely?",
        "what is a game?",
        "what is a video game?",
        "what is a computer?",
        "what is music?",
        "what is a library?",
        "what is gravity?",
        "what is a volcano?",
        "what is photosynthesis?",
        "what is a river?",
        "what is the united states of america?",
        "what is artificial intelligence?",
    }

    # 1. Simple English Wikipedia
    wiki_pretrain: list[str] = []
    wiki_qa: list[tuple[str, str]] = []
    ds_wiki = load_dataset("wikimedia/wikipedia", "20231101.simple", split="train", streaming=True)
    for i, row in enumerate(ds_wiki):
        if i >= max_wiki:
            break
        title = (row.get("title") or "").strip()
        text = (row.get("text") or "").strip()
        if len(text) < 120 or "(disambiguation)" in title.lower():
            continue
        wiki_pretrain.append(text[:1500])
        if (
            len(wiki_qa) < 4500
            and title
            and title.lower() not in held_out_titles
            and "(" not in title
        ):
            lead = _lead_sentences(text)
            if 40 <= len(lead) <= 320:
                wiki_qa.append((f"What is {title}?", lead))

    # 2. FineWeb-Edu
    edu_pretrain: list[str] = []
    ds_edu = load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True)
    for i, row in enumerate(ds_edu):
        if i >= max_edu:
            break
        text = (row.get("text") or "").strip()
        if len(text) >= 120:
            edu_pretrain.append(text[:1500])

    # 3. SmolTalk everyday-conversations
    smol_pretrain: list[str] = []
    smol_convos: list[list[tuple[str, str]]] = []
    ds_smol = load_dataset(
        "HuggingFaceTB/smoltalk", "everyday-conversations", split="train", streaming=True
    )
    for i, row in enumerate(ds_smol):
        if i >= max_smoltalk:
            break
        msgs = row.get("messages") or []
        turns: list[tuple[str, str]] = []
        j = 0
        while j + 1 < len(msgs):
            if msgs[j].get("role") == "user" and msgs[j + 1].get("role") == "assistant":
                u = (msgs[j].get("content") or "").strip()
                a = (msgs[j + 1].get("content") or "").strip()
                if u and a:
                    turns.append((u, a))
                j += 2
            else:
                j += 1
        if turns:
            smol_convos.append(turns)
            smol_pretrain.append("\n".join(f"User: {u}\nAssistant: {a}" for u, a in turns))

    # 4. TinyStories (reuse existing file if present)
    tiny_stories: list[str] = []
    shared_tiny = Path("data/tinystories_train.txt")
    if shared_tiny.exists():
        tiny_stories = shared_tiny.read_text(encoding="utf-8").split("\n\n")[:6000]

    # 5. Train 4096-vocab BPE tokenizer
    tok_corpus = data_dir / "tokenizer_corpus.txt"
    tok_sample = wiki_pretrain[:12000] + edu_pretrain[:6000] + smol_pretrain * 2 + tiny_stories[:3000]
    tok_corpus.write_text("\n\n".join(tok_sample), encoding="utf-8")
    if not tok_path.exists():
        train_bpe_tokenizer(tok_corpus, tok_path, vocab_size=vocab_size)
    tok = SimpleTokenizer.from_file(tok_path)

    # 6. Pretraining arrays
    rng = random.Random(seed)
    all_pretrain = wiki_pretrain + edu_pretrain + smol_pretrain * 2 + tiny_stories
    rng.shuffle(all_pretrain)
    n_val_docs = max(200, int(len(all_pretrain) * 0.015))
    val_docs = all_pretrain[:n_val_docs]
    train_docs = all_pretrain[n_val_docs:]

    def _tok_docs(docs: list[str]) -> np.ndarray:
        ids: list[int] = []
        for d in docs:
            ids.append(tok.bos_id)
            ids.extend(tok.encode(d, add_bos=False, add_eos=False))
            ids.append(tok.eos_id)
        return np.asarray(ids, dtype=np.uint16)

    np.save(train_npy, _tok_docs(train_docs))
    np.save(val_npy, _tok_docs(val_docs))

    # 7. Deduplicated holdout-clean SFT (closed-book + grounded + chat)
    seen_pairs: set[tuple[str, ...]] = set()
    encoded_chat: list[tuple[torch.Tensor, torch.Tensor]] = []

    def _try_add(turns: list[tuple[str, str]], max_len: int = max_seq_len) -> bool:
        key = tuple(item for u, a in turns for item in (u.strip().lower(), a.strip().lower()))
        if key in seen_pairs:
            return False
        if any(u.strip().lower() in held_out_prompts for u, _ in turns):
            return False
        enc = _encode_chat_turns(turns, tok, max_seq_len=max_len)
        if enc is None:
            return False
        seen_pairs.add(key)
        encoded_chat.append(enc)
        return True

    smol_added = 0
    for turns in smol_convos:
        for k in range(len(turns)):
            if _try_add([turns[k]]):
                smol_added += 1
            if k + 1 < len(turns) and smol_added < 5000:
                if _try_add([turns[k], turns[k + 1]]):
                    smol_added += 1

    # Closed-book + Grounded comprehension pairs
    for q, lead in wiki_qa:
        _try_add([(q, lead)])
        g_enc = _encode_grounded_pair(lead, q, lead, tok, max_seq_len=max_seq_len)
        if g_enc is not None:
            encoded_chat.append(g_enc)

    try:
        alp_added = 0
        ds_alp = load_dataset("tatsu-lab/alpaca", split="train", streaming=True)
        for i, row in enumerate(ds_alp):
            if i >= 18000 or alp_added >= 2000:
                break
            ctx = (row.get("input") or "").strip()
            inst = (row.get("instruction") or "").strip()
            out = (row.get("output") or "").strip()
            if ctx or not inst or not out:
                continue
            if _try_add([(inst, out)], max_len=min(140, max_seq_len)):
                alp_added += 1
    except Exception as exc:
        print(f"Warning: skipping Alpaca stream ({exc})")

    for u, a in CORE_CHAT_EXAMPLES:
        _try_add([(u, a)])
    for turns in CORE_MULTI_TURN_EXAMPLES:
        _try_add(turns)

    rng.shuffle(encoded_chat)
    n_val_chat = max(64, int(len(encoded_chat) * 0.05))
    torch.save(encoded_chat[:n_val_chat], chat_val_pt)
    torch.save(encoded_chat[n_val_chat:], chat_train_pt)

    return {
        "tokenizer": tok_path,
        "train_tokens": train_npy,
        "val_tokens": val_npy,
        "chat_train": chat_train_pt,
        "chat_val": chat_val_pt,
    }


class ChatBatchSampler:
    """Padded batch sampler for conversational SFT with -100 prompt masking."""

    def __init__(
        self,
        pt_path: Path,
        batch_size: int,
        seq_len: int,
        pad_id: int,
        seed: int = 42,
    ) -> None:
        self.items: list[tuple[torch.Tensor, torch.Tensor]] = torch.load(
            pt_path, map_location="cpu", weights_only=True
        )
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.pad_id = pad_id
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.items)

    def next_batch(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        chosen = [self.items[self.rng.randrange(len(self.items))] for _ in range(self.batch_size)]
        x = torch.full((self.batch_size, self.seq_len), self.pad_id, dtype=torch.long)
        y = torch.full((self.batch_size, self.seq_len), -100, dtype=torch.long)

        for i, (inp, tgt) in enumerate(chosen):
            n = min(len(inp), self.seq_len)
            x[i, :n] = inp[:n]
            y[i, :n] = tgt[:n]

        return x.to(device), y.to(device)
