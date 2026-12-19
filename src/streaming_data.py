"""Streaming pretraining and SQuAD + SmolTalk + Tool/Search SFT data pipeline for Kaggle T4 x2."""

from __future__ import annotations

import hashlib
import itertools
import json
import random
import re
import time
from pathlib import Path
from typing import Iterator

import numpy as np
import torch
from torch.utils.data import IterableDataset

from .chat_data import (
    CORE_CHAT_EXAMPLES,
    _encode_chat_turns,
    _encode_grounded_pair,
)

CORE_MULTI_TURN_EXAMPLES: list[list[tuple[str, str]]] = [
    [
        ("hello", "Hello! How can I help you today?"),
        ("who are you", "I am LittleBit, a tiny recursive language model trained from scratch."),
    ],
    [
        ("hello", "Hello! How can I help you today?"),
        ("what can you do", "I can chat with you, answer questions from context, and search when needed."),
    ],
    [
        ("how are you", "I am doing great, thanks for asking! How are you?"),
        ("i am good", "Glad to hear that! What would you like to talk about?"),
    ],
]
from .tokenizer import (
    SEARCH_END,
    SEARCH_START,
    TOOL_SPECIAL_TOKENS,
    SimpleTokenizer,
    train_bpe_tokenizer,
)

TOOL_SEARCH_EXAMPLES: list[tuple[str, str, str | None, str | None]] = [
    ("What is the population of Tokyo?", "population of Tokyo", "Tokyo has a population of about 14 million people in the city proper.", "Tokyo has a population of about 14 million people in the city proper."),
    ("Who won the 2024 World Series?", "2024 World Series winner", "The Los Angeles Dodgers won the 2024 World Series.", "The Los Angeles Dodgers won the 2024 World Series."),
    ("What is the current price of gold?", "current price of gold", None, None),
    ("How tall is Mount Everest?", "height of Mount Everest", "Mount Everest is 8,848.86 meters tall.", "Mount Everest is 8,848.86 meters tall."),
    ("Who is the current Prime Minister of Japan?", "current Prime Minister of Japan", None, None),
    ("What is the weather in Paris today?", "weather in Paris today", None, None),
    ("When was the Python programming language released?", "Python programming language release date", "Python was first released in 1991 by Guido van Rossum.", "Python was first released in 1991 by Guido van Rossum."),
    ("What is the distance from Earth to Mars?", "distance from Earth to Mars", "The distance from Earth to Mars varies from about 54.6 million km to 401 million km.", "The distance between Earth and Mars ranges from about 54.6 million km to 401 million km."),
    ("What are the latest news headlines?", "latest news headlines", None, None),
    ("How many people live in Brazil?", "population of Brazil", "Brazil has a population of over 215 million people.", "Brazil has a population of over 215 million people."),
]


def train_v8_tokenizer_and_val(
    out_dir: Path,
    vocab_size: int = 8192,
    val_tokens_target: int = 500_000,
    seed: int = 42,
    recipe: str = "v10",
) -> dict[str, Path]:
    """Train the BPE tokenizer (with tool/context tokens) and build the validation shard.

    recipe="v10" takes validation from rows that pretraining also reads; "clean" uses held-out text only.
    """
    from datasets import load_dataset

    out_dir = Path(out_dir)
    tok_path = out_dir / "tokenizer.json"
    val_npy = out_dir / "val_tokens.npy"
    if recipe == "clean" and tok_path.exists():
        return _add_clean_val(out_dir)
    if tok_path.exists() and val_npy.exists():
        return {"tokenizer": tok_path, "val_tokens": val_npy}

    out_dir.mkdir(parents=True, exist_ok=True)
    edu_docs: list[str] = []
    wiki_docs: list[str] = []
    smol_docs: list[str] = []

    ds_edu = load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True)
    for i, row in enumerate(ds_edu):
        if i >= 6000:
            break
        txt = (row.get("text") or "").strip()
        if len(txt) >= 120:
            edu_docs.append(txt[:2000])

    ds_wiki = load_dataset("wikimedia/wikipedia", "20231101.simple", split="train", streaming=True)
    for i, row in enumerate(ds_wiki):
        if i >= 6000:
            break
        txt = (row.get("text") or "").strip()
        if len(txt) >= 120:
            wiki_docs.append(txt[:2000])

    ds_smol = load_dataset("HuggingFaceTB/smoltalk", "everyday-conversations", split="train", streaming=True)
    for i, row in enumerate(ds_smol):
        if i >= 2000:
            break
        msgs = row.get("messages") or []
        parts = []
        for m in msgs:
            role = "User" if m.get("role") == "user" else "Assistant"
            c = (m.get("content") or "").strip()
            if c:
                parts.append(f"{role}: {c}")
        if parts:
            smol_docs.append("\n".join(parts))

    corpus_txt = out_dir / "tokenizer_corpus.txt"
    corpus_txt.write_text("\n\n".join(edu_docs + wiki_docs + smol_docs * 2), encoding="utf-8")
    if not tok_path.exists():
        train_bpe_tokenizer(
            corpus_txt,
            tok_path,
            vocab_size=vocab_size,
            extra_special_tokens=TOOL_SPECIAL_TOKENS,
        )
    if recipe == "clean":
        return _add_clean_val(out_dir)
    tok = SimpleTokenizer.from_file(tok_path)

    # Deterministic validation shard (~500k tokens); these rows are also in the "v10" training stream
    rng = random.Random(seed + 999)
    val_pool = edu_docs[-800:] + wiki_docs[-800:] + smol_docs[-400:]
    rng.shuffle(val_pool)
    val_ids: list[int] = []
    for doc in val_pool:
        val_ids.append(tok.bos_id)
        val_ids.extend(tok.encode(doc, add_bos=False, add_eos=False))
        val_ids.append(tok.eos_id)
        if len(val_ids) >= val_tokens_target:
            break
    np.save(val_npy, np.asarray(val_ids[:val_tokens_target], dtype=np.uint16))
    return {"tokenizer": tok_path, "val_tokens": val_npy}


def _add_clean_val(out_dir: Path) -> dict[str, Path]:
    from .clean_val import collect_clean_val_texts, ensure_clean_val  # clean_val imports this module

    tok_path = out_dir / "tokenizer.json"
    ensure_clean_val(out_dir, SimpleTokenizer.from_file(tok_path), collect_clean_val_texts)
    return {"tokenizer": tok_path, "val_tokens": out_dir / "val_tokens.npy"}


# "clean" recipe: share of *tokens* per source. No source is repeated within 1B tokens.
CLEAN_TOKEN_SHARES: dict[str, float] = {"edu": 0.80, "wiki": 0.15, "chat": 0.05}
EDU_SAMPLE_GLOB = "sample/10BT/{:03d}_00000.parquet"
EDU_TRAIN_FILES: list[str] = [EDU_SAMPLE_GLOB.format(i) for i in range(13)]
EDU_VAL_FILE: str = EDU_SAMPLE_GLOB.format(13)  # never used for training


def is_held_out_article(title: str) -> bool:
    """Deterministically reserve ~2% of Simple Wikipedia articles for validation."""
    return int(hashlib.md5(title.strip().lower().encode("utf-8")).hexdigest(), 16) % 50 == 0


def chat_row_to_text(row: dict) -> str:
    """Render one SmolTalk row with the same User:/Assistant: labels used in SFT."""
    names = {"user": "User", "assistant": "Assistant", "system": "System"}
    return "\n".join(
        f"{names.get(m.get('role'), 'User')}: {(m.get('content') or '').strip()}"
        for m in row.get("messages") or []
        if (m.get("content") or "").strip()
    )


class StreamingPackedPretrainDataset(IterableDataset):
    """DDP-sharded streaming dataset that packs documents into (seq_len + 1)-token windows.

    recipe="v10":   what v8-v10 trained on: 70/20/10% of *documents* from FineWeb-Edu, SimpleWiki and the
                    2,260-row SmolTalk everyday set (~79 passes in 1B tokens), documents cut at 4,000 characters.
    recipe="clean": token shares from CLEAN_TOKEN_SHARES, whole documents, a ~410k-row chat set, always-seeded
                    shuffling, and validation documents excluded.
    """

    def __init__(
        self,
        tok_path: Path,
        seq_len: int = 512,
        rank: int = 0,
        world_size: int = 1,
        skip_docs: int = 0,
        synthetic_only: bool = False,
        stream_seed: int | None = None,
        max_stream_retries: int = 8,
        retry_backoff_sec: float = 1.0,
        recipe: str = "v10",
        shuffle_windows: int = 2048,
    ) -> None:
        super().__init__()
        if recipe not in ("v10", "clean"):
            raise ValueError(f"Unknown data recipe: {recipe!r}")
        self.recipe = recipe
        self.shuffle_windows = shuffle_windows
        self.tokens_by_source: dict[str, int] = {k: 0 for k in CLEAN_TOKEN_SHARES}
        self.tok = SimpleTokenizer.from_file(tok_path)
        self.seq_len = seq_len
        self.rank = rank
        self.world_size = world_size
        self.skip_docs = skip_docs
        self.synthetic_only = synthetic_only
        self.stream_seed = stream_seed
        self.max_stream_retries = max_stream_retries
        self.retry_backoff_sec = retry_backoff_sec
        self.docs_seen = 0

    def _open_stream(self, name: str, config: str | None, cycle: int):
        from datasets import load_dataset

        if config is None:
            ds = load_dataset(name, split="train", streaming=True)
        else:
            ds = load_dataset(name, config, split="train", streaming=True)
        if self.stream_seed is not None:
            ds = ds.shuffle(seed=self.stream_seed + cycle, buffer_size=500)
        return iter(ds)

    def _iter_documents(self) -> Iterator[str]:
        if self.synthetic_only:
            sample = "Once upon a time, a tiny robot read a book about science and math in the library. "
            for _ in range(10000):
                yield sample * 4
            return

        edu_cycle, wiki_cycle, smol_cycle = 0, 0, 0
        edu_it = self._open_stream("HuggingFaceFW/fineweb-edu", "sample-10BT", edu_cycle)
        wiki_it = self._open_stream("wikimedia/wikipedia", "20231101.simple", wiki_cycle)
        smol_it = self._open_stream("HuggingFaceTB/smoltalk", "everyday-conversations", smol_cycle)
        err_counts = {"edu": 0, "wiki": 0, "smol": 0}

        def _reopen(src_name: str) -> None:
            nonlocal edu_cycle, wiki_cycle, smol_cycle, edu_it, wiki_it, smol_it
            if src_name == "wiki":
                wiki_cycle += 1
                wiki_it = self._open_stream("wikimedia/wikipedia", "20231101.simple", wiki_cycle)
            elif src_name == "smol":
                smol_cycle += 1
                smol_it = self._open_stream("HuggingFaceTB/smoltalk", "everyday-conversations", smol_cycle)
            else:
                edu_cycle += 1
                edu_it = self._open_stream("HuggingFaceFW/fineweb-edu", "sample-10BT", edu_cycle)

        # 70% Edu, 20% SimpleWiki, 10% SmolTalk cycle of 10
        schedule = ["edu"] * 7 + ["wiki"] * 2 + ["smol"]
        idx = 0
        while True:
            src = schedule[idx % 10]
            idx += 1
            try:
                if src == "edu":
                    row = next(edu_it)
                    txt = (row.get("text") or "").strip()
                elif src == "wiki":
                    row = next(wiki_it)
                    txt = (row.get("text") or "").strip()
                else:
                    row = next(smol_it)
                    msgs = row.get("messages") or []
                    txt = "\n".join(
                        f"{'User' if m.get('role') == 'user' else 'Assistant'}: {(m.get('content') or '').strip()}"
                        for m in msgs
                        if (m.get('content') or '').strip()
                    )
                err_counts[src] = 0
            except StopIteration:
                _reopen(src)
                continue
            except Exception as exc:
                err_counts[src] += 1
                if err_counts[src] > self.max_stream_retries:
                    raise
                delay = min(15.0, self.retry_backoff_sec * (2 ** (err_counts[src] - 1)))
                print(
                    f"[rank {self.rank}] Stream '{src}' transient error ({exc}); "
                    f"reopening (retry {err_counts[src]}/{self.max_stream_retries}) in {delay:.1f}s"
                )
                if delay > 0:
                    time.sleep(delay)
                try:
                    _reopen(src)
                except Exception:
                    pass
                continue

            if len(txt) >= 80:
                yield txt[:4000]

    def _open_clean_stream(self, src: str, cycle: int) -> Iterator[str]:
        from datasets import load_dataset

        seed = (self.stream_seed if self.stream_seed is not None else 42) + cycle
        if src == "edu":
            ds = load_dataset("HuggingFaceFW/fineweb-edu", data_files=EDU_TRAIN_FILES, split="train", streaming=True)
        elif src == "wiki":
            ds = load_dataset("wikimedia/wikipedia", "20231101.simple", split="train", streaming=True)
        else:
            ds = load_dataset("HuggingFaceTB/smoltalk", "smol-magpie-ultra", split="train", streaming=True)
        for row in ds.shuffle(seed=seed, buffer_size=2000):
            if src == "wiki" and is_held_out_article(row.get("title") or ""):
                continue
            txt = chat_row_to_text(row) if src == "chat" else (row.get("text") or "").strip()
            if len(txt) >= 80:
                yield txt

    def _iter_clean_documents(self) -> Iterator[tuple[str, str]]:
        """Yield (source, text), always from the source furthest below its token share."""
        cycles = {k: 0 for k in CLEAN_TOKEN_SHARES}
        chars = {k: 0 for k in CLEAN_TOKEN_SHARES}  # chars track tokens closely and need no tokenizing
        errors = {k: 0 for k in CLEAN_TOKEN_SHARES}
        used = {k: 0 for k in CLEAN_TOKEN_SHARES}  # documents taken in the current pass
        streams = {k: self._open_clean_stream(k, 0) for k in CLEAN_TOKEN_SHARES}
        while True:
            src = min(CLEAN_TOKEN_SHARES, key=lambda k: chars[k] / CLEAN_TOKEN_SHARES[k])
            try:
                txt = next(streams[src])
                errors[src] = 0
            except StopIteration:
                cycles[src] += 1
                used[src] = 0
                print(f"[rank {self.rank}] Source '{src}' is exhausted; starting pass {cycles[src] + 1}")
                streams[src] = self._open_clean_stream(src, cycles[src])
                continue
            except Exception as exc:
                errors[src] += 1
                if errors[src] > self.max_stream_retries:
                    raise
                delay = min(15.0, self.retry_backoff_sec * (2 ** (errors[src] - 1)))
                print(f"[rank {self.rank}] Stream '{src}' error ({exc}); retry {errors[src]} in {delay:.1f}s")
                time.sleep(delay)
                # Same seed gives the same order, so skipping what was used neither repeats nor loses documents
                streams[src] = itertools.islice(self._open_clean_stream(src, cycles[src]), used[src], None)
                continue
            used[src] += 1
            chars[src] += len(txt)
            yield src, txt

    def _iter_clean_windows(self) -> Iterator[list[int]]:
        need = self.seq_len + 1
        rng = random.Random((self.stream_seed if self.stream_seed is not None else 42) * 1000 + self.rank)
        pool: list[list[int]] = []  # shuffles windows, so one long document does not fill a whole batch
        buf: list[int] = []
        for doc_idx, (src, doc) in enumerate(self._iter_clean_documents()):
            self.docs_seen = doc_idx + 1
            if doc_idx < self.skip_docs or (doc_idx % self.world_size) != self.rank:
                continue
            ids = self.tok.encode(doc, add_bos=False, add_eos=False)
            self.tokens_by_source[src] += len(ids) + 2
            buf += [self.tok.bos_id, *ids, self.tok.eos_id]
            pos = 0
            while len(buf) - pos >= need:
                window = buf[pos : pos + need]
                pos += self.seq_len
                if len(pool) < self.shuffle_windows:
                    pool.append(window)
                else:
                    j = rng.randrange(len(pool))
                    yield pool[j]
                    pool[j] = window
            buf = buf[pos:]

    def __iter__(self) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        if self.recipe == "clean" and not self.synthetic_only:
            for window in self._iter_clean_windows():
                t = torch.tensor(window, dtype=torch.long)
                yield t[:-1], t[1:]
            return
        buf: list[int] = []
        need = self.seq_len + 1
        for doc_idx, doc in enumerate(self._iter_documents()):
            self.docs_seen = doc_idx + 1
            if doc_idx < self.skip_docs:
                continue
            if (doc_idx % self.world_size) != self.rank:
                continue
            buf.append(self.tok.bos_id)
            buf.extend(self.tok.encode(doc, add_bos=False, add_eos=False))
            buf.append(self.tok.eos_id)

            while len(buf) >= need:
                chunk = buf[:need]
                buf = buf[self.seq_len :]
                x = torch.tensor(chunk[:-1], dtype=torch.long)
                y = torch.tensor(chunk[1:], dtype=torch.long)
                yield x, y


_HELD_OUT_TOOL_ENTITIES: tuple[str, ...] = (
    "nobel peace prize in 2023",
    "population of canada",
    "weather in berlin",
    "ceo of apple",
    "stock price of microsoft",
)


def build_diverse_search_examples(seed: int = 42) -> list[tuple[str, str]]:
    """Generate ~450 diverse <|search|>...<|/search|> SFT pairs excluding held-out tool entities."""
    places_pop = [
        "London", "Paris", "New York City", "Seoul", "Mexico City", "Cairo",
        "Sydney", "Toronto", "Madrid", "Rome", "Bangkok", "Jakarta", "Lagos",
        "Mumbai", "Delhi", "Osaka", "Istanbul", "Nairobi", "Lima", "Bogota",
        "Australia", "Germany", "France", "Spain", "Italy", "Poland", "Sweden",
        "Norway", "Portugal", "Greece", "Thailand", "Vietnam", "Argentina", "Chile",
        "Peru", "Kenya", "Morocco", "South Korea", "Indonesia", "Malaysia",
    ]
    cities_weather = [
        "London", "Tokyo", "New York", "Madrid", "Rome", "Seoul", "Sydney",
        "Toronto", "Chicago", "Miami", "Seattle", "Denver", "Boston", "Austin",
        "Dublin", "Amsterdam", "Vienna", "Prague", "Lisbon", "Athens",
        "Cairo", "Bangkok", "Singapore", "Manila", "Oslo", "Helsinki",
    ]
    companies_ceo = [
        "Google", "Amazon", "Meta", "Tesla", "Nvidia", "Netflix", "Adobe",
        "Intel", "AMD", "IBM", "Oracle", "Salesforce", "Spotify", "Uber",
        "Airbnb", "Sony", "Samsung", "Toyota", "Nike", "Starbucks",
    ]
    tickers = [
        "Tesla", "Nvidia", "Amazon", "Google", "Meta", "Netflix", "AMD",
        "Intel", "Apple", "Coca-Cola", "Disney", "Boeing", "Ford", "Bitcoin",
        "Ethereum", "silver", "crude oil", "copper", "platinum", "natural gas",
    ]
    countries_leader = [
        "France", "Germany", "United Kingdom", "Italy", "Spain", "Brazil",
        "India", "South Korea", "Australia", "Mexico", "Argentina", "Poland",
        "Sweden", "Norway", "Greece", "Turkey", "Indonesia", "Thailand",
    ]
    distance_pairs = [
        ("Earth", "the Moon"), ("Earth", "Jupiter"), ("Earth", "Venus"),
        ("London", "Paris"), ("New York", "Los Angeles"), ("Tokyo", "Osaka"),
        ("Sydney", "Melbourne"), ("Cairo", "Nairobi"), ("Madrid", "Lisbon"),
        ("Rome", "Milan"), ("Seoul", "Busan"), ("Toronto", "Montreal"),
    ]
    releases = [
        ("Java", "Java programming language"), ("Rust", "Rust programming language"),
        ("Go", "Go programming language"), ("TypeScript", "TypeScript"),
        ("Linux", "Linux kernel"), ("Git", "Git version control"),
        ("Docker", "Docker"), ("Kubernetes", "Kubernetes"),
        ("PyTorch", "PyTorch"), ("TensorFlow", "TensorFlow"),
        ("the iPhone", "first iPhone"), ("Wikipedia", "Wikipedia"),
        ("YouTube", "YouTube"), ("Minecraft", "Minecraft"),
    ]
    awards_and_events = [
        ("Who won the Best Picture Oscar in 2024?", "2024 Oscar Best Picture winner"),
        ("Who won the Nobel Prize in Physics in 2024?", "2024 Nobel Prize in Physics winner"),
        ("Who won the Nobel Prize in Chemistry in 2024?", "2024 Nobel Prize in Chemistry winner"),
        ("Who won the 2024 UEFA Champions League?", "2024 UEFA Champions League winner"),
        ("Who won the Super Bowl in 2024?", "2024 Super Bowl winner"),
        ("Who won the 2024 NBA Finals?", "2024 NBA Finals winner"),
        ("Who won the Tour de France in 2024?", "2024 Tour de France winner"),
        ("Who won Wimbledon men's singles in 2024?", "2024 Wimbledon men's singles winner"),
        ("What is the latest score in the Premier League?", "latest Premier League standings"),
        ("What are the current NBA standings?", "current NBA standings"),
        ("What are the top technology news headlines today?", "latest technology news headlines"),
        ("What are the latest space exploration updates?", "latest space exploration news"),
        ("What is the current exchange rate from USD to EUR?", "current USD to EUR exchange rate"),
        ("What is the current exchange rate from GBP to USD?", "current GBP to USD exchange rate"),
        ("What time is it right now in Tokyo?", "current time in Tokyo"),
        ("What time is it right now in New York?", "current time in New York"),
    ]

    pairs: list[tuple[str, str]] = []
    pop_templates = [
        ("What is the population of {p}?", "population of {p}"),
        ("How many people live in {p}?", "population of {p}"),
        ("What is the current population of {p}?", "current population of {p}"),
    ]
    for i, place in enumerate(places_pop):
        for q_t, s_t in pop_templates:
            if (i + len(q_t)) % 2 == 0 or len(pairs) < 120:
                pairs.append((q_t.format(p=place), s_t.format(p=place)))

    weather_templates = [
        ("What is the weather in {c} today?", "weather in {c} today"),
        ("What is the weather in {c} right now?", "current weather in {c}"),
        ("Is it raining in {c} right now?", "current weather in {c}"),
        ("What is the forecast for {c} tomorrow?", "weather forecast for {c} tomorrow"),
    ]
    for city in cities_weather:
        for q_t, s_t in weather_templates:
            pairs.append((q_t.format(c=city), s_t.format(c=city)))

    for comp in companies_ceo:
        pairs.append((f"Who is the current CEO of {comp}?", f"current CEO of {comp}"))
        pairs.append((f"Who runs {comp} right now?", f"current CEO of {comp}"))

    for asset in tickers:
        pairs.append((f"What is the stock price of {asset} today?", f"current price of {asset}"))
        pairs.append((f"What is the current price of {asset}?", f"current price of {asset}"))

    for country in countries_leader:
        pairs.append((f"Who is the current leader of {country}?", f"current leader of {country}"))

    for a, b in distance_pairs:
        pairs.append((f"What is the distance from {a} to {b}?", f"distance from {a} to {b}"))
        pairs.append((f"How far is {a} from {b}?", f"distance from {a} to {b}"))

    for name, qname in releases:
        pairs.append((f"When was {name} released?", f"{qname} release date"))

    games_and_media = [
        ("Elden Ring", "Elden Ring reviews"), ("Baldur's Gate 3", "Baldur's Gate 3 reviews"),
        ("Hollow Knight", "Hollow Knight reviews"), ("Stardew Valley", "Stardew Valley reviews"),
        ("The Witcher 3", "The Witcher 3 reviews"), ("Cyberpunk 2077", "Cyberpunk 2077 reviews"),
        ("Hades", "Hades game reviews"), ("Terraria", "Terraria reviews"),
        ("Celeste", "Celeste game reviews"), ("Red Dead Redemption 2", "Red Dead Redemption 2 reviews"),
        ("Dune Part Two", "Dune Part Two movie reviews"), ("Oppenheimer", "Oppenheimer movie reviews"),
        ("Spider-Man Across the Spider-Verse", "Across the Spider-Verse reviews"),
        ("Interstellar", "Interstellar movie reviews"), ("Spirited Away", "Spirited Away reviews"),
        ("Subnautica", "Subnautica game reviews"), ("Factorio", "Factorio reviews"),
        ("Portal 2", "Portal 2 reviews"), ("Skyrim", "Skyrim reviews"), ("Zelda Tears of the Kingdom", "Zelda Tears of the Kingdom reviews"),
    ]
    tech_products = [
        "iPhone 16", "Steam Deck OLED", "PlayStation 5 Pro", "Nintendo Switch 2",
        "RTX 5080", "RX 7800 XT", "MacBook Air M3", "Pixel 9", "Galaxy S25",
        "Raspberry Pi 5", "Kindle Paperwhite", "AirPods Pro",
    ]

    for title, qtitle in games_and_media:
        pairs.append((f"Is {title} a good game?", qtitle))
        pairs.append((f"What is the video game {title}?", title))
        pairs.append((f"What is {title}?", title))
        pairs.append((f"Tell me about {title}.", title))
        pairs.append((f"What are the reviews for {title}?", qtitle))
        pairs.append((f"Tell me the latest news about {title}.", f"{title} latest news"))

    for prod in tech_products:
        pairs.append((f"What is the {prod}?", prod))
        pairs.append((f"How much does the {prod} cost right now?", f"{prod} current price"))
        pairs.append((f"Is the {prod} worth buying?", f"{prod} reviews"))
        pairs.append((f"What are the specs of the {prod}?", f"{prod} specifications"))

    # Verbatim entity-copy search pairs (people, historical figures, events, landmarks)
    # Prevents query hallucination on "Who is <person>?" / "Tell me about <topic>" prompts.
    notable_people = [
        "Albert Einstein", "Marie Curie", "Isaac Newton", "Nikola Tesla", "Ada Lovelace",
        "Alan Turing", "Charles Darwin", "Galileo Galilei", "Leonardo da Vinci", "Aristotle",
        "Cleopatra", "Julius Caesar", "Napoleon Bonaparte", "Winston Churchill", "Abraham Lincoln",
        "Nelson Mandela", "Mahatma Gandhi", "Martin Luther King Jr.", "Rosa Parks", "Joan of Arc",
        "William Shakespeare", "Wolfgang Amadeus Mozart", "Ludwig van Beethoven", "Frida Kahlo",
        "Vincent van Gogh", "Pablo Picasso", "Amelia Earhart", "Neil Armstrong", "Yuri Gagarin",
        "Stephen Hawking", "Richard Feynman", "Carl Sagan", "Jane Goodall", "Katherine Johnson",
        "Grace Hopper", "Tim Berners-Lee", "Linus Torvalds", "Hayao Miyazaki", "Shigeru Miyamoto",
        "Hideo Kojima", "J. R. R. Tolkien", "Agatha Christie", "Mary Shelley", "George Orwell",
    ]
    notable_events_places = [
        "World War I", "World War II", "The Cold War", "The Renaissance", "The Industrial Revolution",
        "Apollo 11", "The French Revolution", "The Roman Empire", "The Silk Road", "The Space Race",
        "Machu Picchu", "The Great Wall of China", "Angkor Wat", "Petra", "Stonehenge",
        "Mount Kilimanjaro", "The Mariana Trench", "Yellowstone National Park", "The Serengeti",
        "Chernobyl disaster", "Fall of the Berlin Wall", "Magna Carta", "Treaty of Versailles",
    ]
    for person in notable_people:
        pairs.append((f"Who is {person}?", person))
        pairs.append((f"Who was {person}?", person))
        pairs.append((f"Tell me about {person}.", person))
    for topic in notable_events_places:
        pairs.append((f"What is {topic}?", topic))
        pairs.append((f"What happened in {topic}?", topic))
        pairs.append((f"Tell me about {topic}.", topic))

    pairs.extend(awards_and_events)

    filtered: list[tuple[str, str]] = []
    seen_q: set[str] = set()
    for q, query in pairs:
        low = q.lower()
        if any(ent in low for ent in _HELD_OUT_TOOL_ENTITIES):
            continue
        if low in seen_q:
            continue
        seen_q.add(low)
        filtered.append((q, f"{SEARCH_START}{query}{SEARCH_END}"))

    rng = random.Random(seed)
    rng.shuffle(filtered)
    return filtered[:1800]


def build_inline_grounded_examples(max_examples: int = 500, seed: int = 42) -> list[tuple[str, str]]:
    """Generate plain inline grounded QA (no Context:/Question: prefix) so the model reads facts from normal chat."""
    rng = random.Random(seed + 313)
    names = [
        "Aiden", "Clara", "Mateo", "Nadia", "Soren", "Keiko", "Tariq", "Freya",
        "Lukas", "Priya", "Devon", "Yuki", "Omar", "Elise", "Bram", "Zara",
        "Hector", "Ines", "Rohan", "Tessa", "Kamil", "Mina", "Gideon", "Sora",
    ]
    colors = ["red", "blue", "green", "yellow", "silver", "orange", "purple", "black", "white", "gold"]
    items = ["bicycle", "backpack", "jacket", "skateboard", "notebook", "umbrella", "helmet", "scarf", "lantern", "kayak"]
    pets = ["cat", "dog", "parrot", "rabbit", "turtle", "hamster", "ferret", "goldfish"]
    cities = ["Lisbon", "Oslo", "Kyoto", "Prague", "Vienna", "Dublin", "Zurich", "Athens", "Seoul", "Ottawa"]

    examples: list[tuple[str, str]] = []
    seen_q: set[str] = set()
    attempts = 0
    while len(examples) < max_examples and attempts < max_examples * 8:
        attempts += 1
        n1, n2 = rng.sample(names, 2)
        kind = attempts % 4
        if kind == 0:
            c1, c2 = rng.sample(colors, 2)
            i1, i2 = rng.sample(items, 2)
            ask_second = (attempts // 4) % 2 == 0
            target_n, target_c, target_i = (n2, c2, i2) if ask_second else (n1, c1, i1)
            q = f"{n1} has a {c1} {i1} and {n2} has a {c2} {i2}. What color is {target_n}'s {target_i}?"
            a = f"{target_n}'s {target_i} is {target_c}."
        elif kind == 1:
            p1, p2 = rng.sample(pets, 2)
            ask_second = (attempts // 4) % 2 == 0
            target_n, target_p = (n2, p2) if ask_second else (n1, p1)
            q = f"{n1} adopted a {p1}, while {n2} adopted a {p2}. Which pet did {target_n} adopt?"
            a = f"{target_n} adopted a {target_p}."
        elif kind == 2:
            ct1, ct2 = rng.sample(cities, 2)
            ask_second = (attempts // 4) % 2 == 0
            target_n, target_ct = (n2, ct2) if ask_second else (n1, ct1)
            q = f"{n1} moved to {ct1} last year and {n2} moved to {ct2}. Which city did {target_n} move to?"
            a = f"{target_n} moved to {target_ct}."
        else:
            c1, c2 = rng.sample(colors, 2)
            i1 = rng.choice(items)
            q = f"Earlier {n1} carried a {c1} {i1}, but later swapped it for a {c2} {i1}. What color is {n1}'s {i1} now?"
            a = f"{n1}'s {i1} is {c2} now."
        low = q.lower()
        if low in seen_q:
            continue
        seen_q.add(low)
        examples.append((q, a))
    return examples


def build_multi_turn_recall_examples(max_examples: int = 600, seed: int = 42) -> list[list[tuple[str, str]]]:
    """Generate diverse 2- and 3-turn conversational memory examples (disjoint from benchmark prompts)."""
    rng = random.Random(seed + 77)
    instruments = ["violin", "cello", "banjo", "trumpet", "flute", "drums", "ukulele", "harp", "oboe", "saxophone", "mandolin", "accordion", "clarinet", "marimba", "bassoon", "harmonica"]
    hobbies = ["pottery", "archery", "woodworking", "beekeeping", "origami", "birdwatching", "calligraphy", "stargazing", "sailing", "knitting", "bouldering", "fencing", "quilting", "kayaking", "sculpting", "engraving"]
    drinks = ["matcha", "espresso", "lemonade", "chamomile", "cider", "cocoa", "kombucha", "chai", "ginger ale", "hibiscus tea", "oolong tea", "apple juice", "iced coffee", "mint tea", "rosemary tea", "barley tea"]
    projects = ["a birdhouse", "a wooden clock", "a solar rover", "a model ship", "a ceramic bowl", "a weather station", "a brass lamp", "a leather satchel", "a garden bench", "a kite frame", "a bookshelf", "a spice rack", "a copper lantern", "a puzzle box", "a bonsai stand", "a drafting stool"]
    destinations = ["Reykjavik", "Kyoto", "Lisbon", "Zurich", "Edinburgh", "Dubrovnik", "Bergen", "Valletta", "Tallinn", "Ghent", "Salzburg", "Funchal", "Bologna", "Antwerp", "Graz", "Ljubljana"]
    nicknames = ["Milo", "Nora", "Bram", "Tessa", "Owen", "Cora", "Finn", "Sable", "Rowan", "Juno", "Elias", "Maren", "Lyle", "Wren", "Dario", "Anya"]
    codes = ["BX-419", "KR-802", "TV-317", "PL-654", "MN-208", "ZD-915", "HG-541", "QW-723", "CL-189", "FR-462", "JP-358", "NV-604", "ST-947", "DK-126", "WY-583", "RP-771"]

    specs: list[tuple[list[str], list[str], list[str], list[str], list[str]]] = [
        (
            instruments,
            ["I started learning to play the {v} this semester.", "Every evening I practice the {v} for half an hour.", "My music teacher is helping me learn the {v}.", "I just bought a second-hand {v} to practice at home."],
            ["That sounds wonderful! Enjoy practicing the {v}.", "Learning the {v} is a rewarding skill."],
            ["Which musical instrument did I say I am learning?", "What instrument am I practicing?", "Remind me which instrument I mentioned earlier."],
            ["You said you are learning to play the {v}.", "You mentioned the {v}."],
        ),
        (
            hobbies,
            ["My weekend hobby is {v} with a local club.", "On Saturdays I usually spend a few hours on {v}.", "Lately I have really been getting into {v}.", "My favorite relaxing pastime is {v}."],
            ["That sounds like a relaxing way to spend your weekends.", "{v} sounds like a really enjoyable pastime!"],
            ["What is my weekend hobby?", "Which pastime did I say I enjoy?", "What hobby did I tell you about?"],
            ["Your hobby is {v}.", "You told me you enjoy {v}."],
        ),
        (
            drinks,
            ["Whenever I study late, I always brew {v}.", "My go-to drink in the afternoon is {v}.", "I always keep {v} on my desk while reading.", "Before starting work, I like to make a cup of {v}."],
            ["A cup of {v} is a nice companion while focusing.", "That sounds refreshing!"],
            ["What drink did I mention earlier?", "What do I like to drink while studying?", "Which beverage did I say is my go-to?"],
            ["You mentioned {v}.", "You said you drink {v}."],
        ),
        (
            projects,
            ["In my garage workshop, I am building {v} from scratch.", "This month my DIY project is making {v}.", "Over the weekend I started crafting {v}.", "I am putting together {v} for a friend."],
            ["Building {v} sounds like a fun hands-on project!", "That sounds like a great workshop project."],
            ["What am I building in my workshop?", "What is my current DIY project?", "Remind me what I am crafting."],
            ["You are building {v}.", "Your project is {v}."],
        ),
        (
            destinations,
            ["Next spring I am flying to {v} for a two-week holiday.", "I just booked my train tickets to {v}.", "My next vacation destination is {v}.", "This autumn I plan to visit {v} for the first time."],
            ["{v} is a great choice for a trip!", "Have a wonderful time visiting {v}!"],
            ["Which destination am I traveling to?", "Where did I say my next trip is?", "Which city am I planning to visit?"],
            ["You are traveling to {v}.", "You said you plan to visit {v}."],
        ),
        (
            nicknames,
            ["My cousin's nickname in our family is {v}.", "Everyone in our neighborhood calls my older sibling {v}.", "My lab partner goes by the name {v}.", "My chess coach is named {v}."],
            ["Got it, I will remember the name {v}.", "Nice, I have noted that name."],
            ["What name did I mention just now?", "Who did I say I was talking about?", "Remind me of the name I told you."],
            ["You mentioned {v}.", "The name you told me is {v}."],
        ),
        (
            codes,
            ["Please remember my workshop locker code: {v}.", "My temporary ticket reference number is {v}.", "Keep track of my storage box tag {v} for me.", "My conference badge ID is {v}."],
            ["Understood, I have noted {v}.", "Got it, I will remember {v}."],
            ["What was the code I asked you to remember?", "What reference code did I give you?", "Remind me of the ID code I shared."],
            ["The code you gave me is {v}.", "Your code is {v}."],
        ),
    ]

    distractors = [
        ("Also, the weather outside looks cloudy today.", "Cloudy days are great for staying cozy indoors."),
        ("By the way, I need to organize my desk later.", "A tidy desk always makes focusing easier."),
        ("I just finished a quick walk around the block.", "Fresh air is a great way to reset your mind."),
    ]

    examples: list[list[tuple[str, str]]] = []
    seen_q: set[tuple[str, str]] = set()
    attempts = 0
    while len(examples) < max_examples and attempts < max_examples * 10:
        attempts += 1
        pool, u1_opts, a1_opts, u2_opts, a2_opts = specs[attempts % len(specs)]
        val = rng.choice(pool)
        u1 = rng.choice(u1_opts).format(v=val)
        a1 = rng.choice(a1_opts).format(v=val)
        u2 = rng.choice(u2_opts).format(v=val)
        a2 = rng.choice(a2_opts).format(v=val)
        key = (u1.lower(), u2.lower())
        if key in seen_q:
            continue
        seen_q.add(key)
        if attempts % 3 == 0:
            du, da = rng.choice(distractors)
            examples.append([(u1, a1), (du, da), (u2, a2)])
        else:
            examples.append([(u1, a1), (u2, a2)])
    return examples


def build_prose_replay_shard(
    out_dir: Path,
    tok_path: Path,
    target_tokens: int = 500_000,
    skip_first_docs: int = 8000,
    seed: int = 42,
    rebuild: bool = False,
) -> Path:
    """Build a local general-prose replay shard (strictly disjoint from val_tokens.npy) for SFT stability."""
    from datasets import load_dataset

    out_dir = Path(out_dir)
    out_npy = out_dir / "prose_replay.npy"
    if not rebuild and out_npy.exists():
        return out_npy

    out_dir.mkdir(parents=True, exist_ok=True)
    tok = SimpleTokenizer.from_file(tok_path)
    docs: list[str] = []

    for ds_name, ds_cfg, limit in [
        ("HuggingFaceFW/fineweb-edu", "sample-10BT", 1800),
        ("wikimedia/wikipedia", "20231101.simple", 1200),
    ]:
        try:
            ds = load_dataset(ds_name, ds_cfg, split="train", streaming=True)
            added = 0
            for idx, row in enumerate(ds):
                if idx < skip_first_docs:
                    continue
                txt = (row.get("text") or "").strip()
                if len(txt) >= 120:
                    docs.append(txt[:2500])
                    added += 1
                    if added >= limit:
                        break
        except Exception as exc:
            print(f"Warning: prose replay partial skip for {ds_name} ({exc})")

    rng = random.Random(seed + 123)
    rng.shuffle(docs)
    ids: list[int] = []
    for doc in docs:
        ids.append(tok.bos_id)
        ids.extend(tok.encode(doc, add_bos=False, add_eos=False))
        ids.append(tok.eos_id)
        if len(ids) >= target_tokens:
            break
    if len(ids) < 2048:
        raise RuntimeError("Failed to collect enough prose replay tokens from HuggingFace streams.")
    np.save(out_npy, np.asarray(ids[:target_tokens], dtype=np.uint16))
    return out_npy


def build_math_examples(max_examples: int = 3000, seed: int = 42) -> list[tuple[str, str]]:
    """Generate varied arithmetic + 1-step word problems while strictly excluding (a+b)%5==0."""
    rng = random.Random(seed)
    examples: list[tuple[str, str]] = []
    seen_q: set[str] = set()

    def _add(q: str, a: str) -> None:
        low = q.lower()
        if low not in seen_q and len(examples) < max_examples:
            seen_q.add(low)
            examples.append((q, a))

    add_templates = [
        ("What is {a} + {b}?", "{a} + {b} is {c}."),
        ("what is {a}+{b}", "{a} + {b} = {c}."),
        ("Calculate {a} + {b}.", "The answer is {c}."),
        ("Add {a} and {b}.", "{a} plus {b} equals {c}."),
    ]
    sub_templates = [
        ("What is {a} - {b}?", "{a} - {b} is {c}."),
        ("what is {a}-{b}", "{a} - {b} = {c}."),
        ("Calculate {a} - {b}.", "The answer is {c}."),
        ("Subtract {b} from {a}.", "{a} minus {b} equals {c}."),
    ]
    mul_templates = [
        ("What is {a} * {b}?", "{a} * {b} is {c}."),
        ("What is {a} times {b}?", "{a} times {b} equals {c}."),
        ("Calculate {a} * {b}.", "The answer is {c}."),
    ]
    word_templates = [
        ("If you have {a} apples and get {b} more, how many apples do you have?", "{a} + {b} = {c}, so you have {c} apples."),
        ("A box holds {a} pencils and you add {b} more. How many pencils are in the box?", "There are {c} pencils in the box."),
        ("There are {a} books on a shelf and you take away {b}. How many books remain?", "{a} - {b} = {c}, so {c} books remain."),
        ("Each bag has {a} marbles. How many marbles are in {b} bags?", "{a} * {b} = {c}, so there are {c} marbles."),
    ]

    attempts = 0
    while len(examples) < max_examples and attempts < max_examples * 8:
        attempts += 1
        kind = attempts % 4
        if kind == 0:
            a = rng.randint(1, 99)
            b = rng.randint(1, 99)
            if (a + b) % 5 == 0:
                continue
            qt, at = rng.choice(add_templates)
            c = a + b
            if a >= 10 and b >= 10:
                a_t, a_o = (a // 10) * 10, a % 10
                b_t, b_o = (b // 10) * 10, b % 10
                t_sum, o_sum = a_t + b_t, a_o + b_o
                ans = f"{a_t} + {b_t} = {t_sum}, and {a_o} + {b_o} = {o_sum}. {t_sum} + {o_sum} = {c}. So {a} + {b} = {c}."
            else:
                ans = at.format(a=a, b=b, c=c)
            _add(qt.format(a=a, b=b), ans)
        elif kind == 1:
            a = rng.randint(5, 120)
            b = rng.randint(1, a)
            qt, at = rng.choice(sub_templates)
            c = a - b
            if a >= 10 and b >= 10:
                b_t, b_o = (b // 10) * 10, b % 10
                mid = a - b_t
                ans = f"{a} - {b_t} = {mid}, and {mid} - {b_o} = {c}. So {a} - {b} = {c}."
            else:
                ans = at.format(a=a, b=b, c=c)
            _add(qt.format(a=a, b=b), ans)
        elif kind == 2:
            a = rng.randint(2, 20)
            b = rng.randint(2, 20)
            qt, at = rng.choice(mul_templates)
            _add(qt.format(a=a, b=b), at.format(a=a, b=b, c=a * b))
        else:
            mode = rng.randint(0, 2)
            if mode == 0:
                a = rng.randint(2, 40)
                b = rng.randint(2, 40)
                if (a + b) % 5 == 0:
                    continue
                qt, at = word_templates[rng.randint(0, 1)]
                _add(qt.format(a=a, b=b), at.format(a=a, b=b, c=a + b))
            elif mode == 1:
                a = rng.randint(10, 60)
                b = rng.randint(1, a - 1)
                qt, at = word_templates[2]
                _add(qt.format(a=a, b=b), at.format(a=a, b=b, c=a - b))
            else:
                a = rng.randint(2, 12)
                b = rng.randint(2, 12)
                qt, at = word_templates[3]
                _add(qt.format(a=a, b=b), at.format(a=a, b=b, c=a * b))

    return examples


def prepare_v8_sft_dataset(
    out_dir: Path,
    tok_path: Path,
    max_seq_len: int = 512,
    max_squad: int = 12000,
    max_smol: int = 6000,
    max_alpaca: int = 3000,
    max_math: int = 3000,
    max_gsm8k: int = 1500,
    seed: int = 42,
    rebuild: bool = False,
) -> dict[str, Path]:
    """Build v8 SFT dataset: SQuAD v2 + SmolTalk + Alpaca + Math/GSM8K + diverse Tool/Search."""
    from datasets import load_dataset

    out_dir = Path(out_dir)
    train_pt = out_dir / "chat_train.pt"
    val_pt = out_dir / "chat_val.pt"
    if not rebuild and train_pt.exists() and val_pt.exists():
        return {"train": train_pt, "val": val_pt}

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
        "who won the nobel peace prize in 2023?",
        "what is the current population of canada?",
        "what is the weather in berlin right now?",
        "who is the current ceo of apple?",
        "what is the stock price of microsoft today?",
    }

    bench_path = Path(__file__).resolve().parent.parent / "benchmarks" / "littlebit_core_bench.json"
    if bench_path.exists():
        bench = json.loads(bench_path.read_text(encoding="utf-8"))
        for cat in bench.get("grounded_trust", {}).values():
            for item in cat:
                held_out_prompts.add(item["question"].strip().lower())
        for cat in bench.get("tool_calibration", {}).values():
            for item in cat:
                held_out_prompts.add(item["prompt"].strip().lower())
        for item in bench.get("multi_turn_memory", []):
            held_out_prompts.add(item["turn1"].strip().lower())
            held_out_prompts.add(item["turn2"].strip().lower())
        for cat in bench.get("core_reasoning", {}).values():
            for item in cat:
                held_out_prompts.add(item["prompt"].strip().lower())

    tok = SimpleTokenizer.from_file(tok_path)
    seen: set[tuple[str, ...]] = set()
    encoded: list[tuple[torch.Tensor, torch.Tensor]] = []

    def _add_turns(turns: list[tuple[str, str]]) -> bool:
        key = tuple(item for u, a in turns for item in (u.strip().lower(), a.strip().lower()))
        if key in seen:
            return False
        if any(u.strip().lower() in held_out_prompts for u, _ in turns):
            return False
        enc = _encode_chat_turns(turns, tok, max_seq_len=max_seq_len)
        if enc is None:
            return False
        seen.add(key)
        encoded.append(enc)
        return True

    # 1. SQuAD v2 grounded reading comprehension (answerable + unanswerable + mismatched off-topic rejection)
    squad_pool_for_mismatch: list[tuple[str, str]] = []
    try:
        squad_ans = 0
        squad_unans = 0
        max_unans = max_squad // 3
        try:
            ds_sq = load_dataset("rajpurkar/squad_v2", split="train", streaming=True)
        except Exception:
            ds_sq = load_dataset("rajpurkar/squad", split="train", streaming=True)
        for row in ds_sq:
            if squad_ans >= max_squad and squad_unans >= max_unans:
                break
            ctx = (row.get("context") or "").strip()
            q = (row.get("question") or "").strip()
            ans_list = (row.get("answers") or {}).get("text") or []
            if not ctx or not q:
                continue
            key = ("squad", ctx[:80].lower(), q.lower())
            if key in seen or q.lower() in held_out_prompts:
                continue
            if ans_list:
                if squad_ans >= max_squad:
                    continue
                ans = ans_list[0].strip()
                if not ans:
                    continue
                if len(squad_pool_for_mismatch) < 2500 and len(ctx) <= 700:
                    squad_pool_for_mismatch.append((ctx, q))
                # Natural varied grounded answers (removed robotic "According to the passage, it is ...")
                if squad_ans % 3 == 0:
                    ans_text = f"Based on the provided information, the answer is {ans}."
                elif squad_ans % 3 == 1:
                    ans_text = f"The answer is {ans}."
                else:
                    ans_text = ans
                # Mix 35% plain inline QA (no Context:/Question: prefix) so normal chat prompts work too
                if squad_ans % 3 == 2 and len(ctx) <= 500:
                    enc = _encode_chat_turns([(f"{ctx}\n\n{q}", ans_text)], tok, max_seq_len=max_seq_len)
                else:
                    enc = _encode_grounded_pair(ctx, q, ans_text, tok, max_seq_len=max_seq_len)
                if enc is not None:
                    seen.add(key)
                    encoded.append(enc)
                    squad_ans += 1
            else:
                if squad_unans >= max_unans:
                    continue
                if squad_unans % 2 == 0:
                    ans = "I cannot find the answer in the provided context."
                else:
                    ans = f"The provided context does not contain that information. {SEARCH_START}{q.rstrip('?')}{SEARCH_END}"
                enc = _encode_grounded_pair(ctx, q, ans, tok, max_seq_len=max_seq_len)
                if enc is not None:
                    seen.add(key)
                    encoded.append(enc)
                    squad_unans += 1
    except Exception as exc:
        print(f"Warning: skipping SQuAD stream ({exc})")

    # 1a. Synthetic mismatched/off-topic search-context rejection (prevents blind extraction from wrong articles)
    if len(squad_pool_for_mismatch) >= 40:
        mismatch_rng = random.Random(seed + 505)
        n_pool = len(squad_pool_for_mismatch)
        mismatch_replies = [
            "The provided context does not contain information to answer that question.",
            "I could not find relevant information about that in the provided context.",
            "That question is not answered by the provided passage.",
        ]
        mismatch_added = 0
        for idx in range(min(1000, n_pool)):
            ctx_a = squad_pool_for_mismatch[idx][0]
            q_b = squad_pool_for_mismatch[(idx + 17) % n_pool][1]
            if q_b.lower() in held_out_prompts:
                continue
            reply = mismatch_replies[idx % len(mismatch_replies)]
            enc = _encode_grounded_pair(ctx_a, q_b, reply, tok, max_seq_len=max_seq_len)
            if enc is not None:
                encoded.append(enc)
                mismatch_added += 1

    # 1b. Dolly-15k grounded context QA (natural full-sentence answers; 40% inline, 60% Context: format)
    try:
        dolly_added = 0
        ds_dolly = load_dataset("databricks/databricks-dolly-15k", split="train", streaming=True)
        for row in ds_dolly:
            if dolly_added >= 2500:
                break
            ctx = (row.get("context") or "").strip()
            inst = (row.get("instruction") or "").strip()
            resp = (row.get("response") or "").strip()
            if not ctx or not inst or not resp:
                continue
            if inst.lower() in held_out_prompts:
                continue
            key = ("dolly_ctx", ctx[:80].lower(), inst.lower())
            if key in seen:
                continue
            if dolly_added % 5 < 2 and len(ctx) <= 500:
                enc = _encode_chat_turns([(f"{ctx}\n\n{inst}", resp)], tok, max_seq_len=max_seq_len)
            else:
                enc = _encode_grounded_pair(ctx, inst, resp, tok, max_seq_len=max_seq_len)
            if enc is not None:
                seen.add(key)
                encoded.append(enc)
                dolly_added += 1
    except Exception as exc:
        print(f"Warning: skipping Dolly context stream ({exc})")

    # 1c. Plain inline grounded facts (no Context:/Question: tags)
    for q, a in build_inline_grounded_examples(max_examples=500, seed=seed):
        _add_turns([(q, a)])

    # 2. Capped SmolTalk everyday-conversations
    smol_added = 0
    ds_smol = load_dataset("HuggingFaceTB/smoltalk", "everyday-conversations", split="train", streaming=True)
    for row in ds_smol:
        if smol_added >= max_smol:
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
            if smol_added >= max_smol:
                break
            if _add_turns([turns[k]]):
                smol_added += 1
            if k + 1 < len(turns) and smol_added < max_smol:
                if _add_turns([turns[k], turns[k + 1]]):
                    smol_added += 1

    # 3. Capped Alpaca QA
    try:
        alp_added = 0
        ds_alp = load_dataset("tatsu-lab/alpaca", split="train", streaming=True)
        for i, row in enumerate(ds_alp):
            if i >= 25000 or alp_added >= max_alpaca:
                break
            ctx = (row.get("input") or "").strip()
            inst = (row.get("instruction") or "").strip()
            out = (row.get("output") or "").strip()
            if ctx or not inst or not out:
                continue
            if _add_turns([(inst, out)]):
                alp_added += 1
    except Exception as exc:
        print(f"Warning: skipping Alpaca stream ({exc})")

    # 4. Synthetic arithmetic + GSM8K step-by-step math
    for q, a in build_math_examples(max_examples=max_math, seed=seed):
        _add_turns([(q, a)])

    try:
        gsm_added = 0
        ds_gsm = load_dataset("openai/gsm8k", "main", split="train", streaming=True)
        for row in ds_gsm:
            if gsm_added >= max_gsm8k:
                break
            q = (row.get("question") or "").strip()
            a = (row.get("answer") or "").strip()
            if not q or not a:
                continue
            a = re.sub(r"<<[^>]*>>", "", a)
            a = re.sub(r"####\s*(.+)", r"Therefore, the answer is \1.", a).strip()
            if _add_turns([(q, a)]):
                gsm_added += 1
    except Exception as exc:
        print(f"Warning: skipping GSM8K stream ({exc})")

    # 5. Tool / Search readiness pairs + Multi-turn recall + Core chat
    # Upsample diverse search pairs slightly (2x) so <|search|> isn't drowned out by 25k chat/SQuAD rows
    search_pairs = build_diverse_search_examples(seed=seed)
    for q, search_reply in search_pairs:
        if q.strip().lower() in held_out_prompts:
            continue
        enc = _encode_chat_turns([(q, search_reply)], tok, max_seq_len=max_seq_len)
        if enc is not None:
            encoded.append(enc)
            encoded.append(enc)

    for turns in build_multi_turn_recall_examples(max_examples=600, seed=seed):
        _add_turns(turns)

    for q, query, ctx, ans in TOOL_SEARCH_EXAMPLES:
        _add_turns([(q, f"{SEARCH_START}{query}{SEARCH_END}")])
        if ctx and ans:
            enc = _encode_grounded_pair(ctx, q, ans, tok, max_seq_len=max_seq_len)
            if enc is not None:
                encoded.append(enc)

    for u, a in CORE_CHAT_EXAMPLES:
        _add_turns([(u, a)])
    for turns in CORE_MULTI_TURN_EXAMPLES:
        _add_turns(turns)

    rng = random.Random(seed)
    rng.shuffle(encoded)
    n_val = max(64, int(len(encoded) * 0.05))
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(encoded[:n_val], val_pt)
    torch.save(encoded[n_val:], train_pt)
    return {"train": train_pt, "val": val_pt}
