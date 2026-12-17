"""Zero-API-key live web search helpers for LittleBitRecursiveLM (<|search|>...<|/search|>)."""

from __future__ import annotations

import html
import json
import re
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass

from .tokenizer import SEARCH_END, SEARCH_START

_USER_AGENT = "LittleBit-Recursive-LLM/1.0 (local research assistant)"
_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")
_PREFIX_RE = re.compile(
    r"^(?:what\s+is|what's|who\s+is|who's|where\s+is|when\s+was|tell\s+me\s+about|explain|define|search\s+for|look\s+up)\s+",
    re.IGNORECASE,
)
_FILLER_RE = re.compile(
    r"^(?:the\s+)?(?:hit|famous|popular|new|upcoming|latest|classic|best)?\s*(?:video\s+game|game|movie|film|show|series|book|song|band|company|person|city|country)\s+",
    re.IGNORECASE,
)


def clean_search_query(query: str) -> str:
    """Strip conversational question prefixes so Wikipedia/DDG search focuses on the core entity."""
    q = _WS_RE.sub(" ", query).strip().rstrip("?.!")
    q2 = _PREFIX_RE.sub("", q).strip()
    q3 = _FILLER_RE.sub("", q2).strip()
    if len(q3) >= 3:
        return q3
    if len(q2) >= 3:
        return q2
    return q


@dataclass
class SearchResult:
    query: str
    context: str
    source: str
    ok: bool
    error: str | None = None


def extract_search_query(reply: str) -> str | None:
    """Extract the query inside <|search|>...<|/search|> (or up to EOL if truncated)."""
    if SEARCH_START not in reply:
        return None
    after = reply.split(SEARCH_START, 1)[1]
    if SEARCH_END in after:
        query = after.split(SEARCH_END, 1)[0]
    else:
        query = after.splitlines()[0] if after else ""
    query = _WS_RE.sub(" ", query).strip().strip("\"'")
    return query or None


def clean_and_trim_text(text: str, max_chars: int = 700) -> str:
    """Strip stray HTML/whitespace and trim cleanly at a sentence boundary."""
    text = html.unescape(text)
    text = _TAG_RE.sub(" ", text)
    text = _WS_RE.sub(" ", text).strip()
    if len(text) <= max_chars:
        return text
    clipped = text[:max_chars]
    # Prefer ending at the last clean sentence terminator within the second half
    last_sent = max(clipped.rfind(". "), clipped.rfind("! "), clipped.rfind("? "))
    if last_sent >= max_chars // 2:
        return clipped[: last_sent + 1].strip()
    last_space = clipped.rfind(" ")
    if last_space > 0:
        clipped = clipped[:last_space]
    return clipped.rstrip(" ,;:") + "..."


def _http_get_json(url: str, timeout: float = 6.0) -> dict:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": _USER_AGENT,
            "Accept": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
    return json.loads(raw)


def fetch_duckduckgo_instant(query: str, timeout: float = 6.0) -> str | None:
    """Fetch a concise answer or abstract from DuckDuckGo's Instant Answer JSON API."""
    q = urllib.parse.quote_plus(query)
    url = f"https://api.duckduckgo.com/?q={q}&format=json&no_html=1&skip_disambig=1"
    data = _http_get_json(url, timeout=timeout)
    parts: list[str] = []
    for key in ("Answer", "AbstractText", "Definition"):
        val = (data.get(key) or "").strip()
        if val and val not in parts:
            parts.append(val)
    if not parts:
        for topic in data.get("RelatedTopics") or []:
            if isinstance(topic, dict) and topic.get("Text"):
                parts.append(str(topic["Text"]).strip())
                if len(parts) >= 2:
                    break
    return " ".join(parts).strip() or None


def fetch_wikipedia_summary(query: str, timeout: float = 6.0) -> tuple[str | None, str | None]:
    """Search Wikipedia for the closest page title and return (title, plain_text_summary)."""
    q = urllib.parse.quote_plus(query)
    search_url = (
        f"https://en.wikipedia.org/w/api.php?action=query&list=search"
        f"&srsearch={q}&srlimit=3&utf8=1&format=json"
    )
    data = _http_get_json(search_url, timeout=timeout)
    hits = (data.get("query") or {}).get("search") or []
    if not hits:
        return None, None

    title = str(hits[0].get("title") or "").strip()
    if not title:
        return None, None

    slug = urllib.parse.quote(title.replace(" ", "_"), safe="")
    summary_url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{slug}"
    try:
        summary_data = _http_get_json(summary_url, timeout=timeout)
        extract = (summary_data.get("extract") or "").strip()
        if extract:
            return title, extract
    except Exception:
        pass

    snippet = (hits[0].get("snippet") or "").strip()
    return (title, snippet) if snippet else (None, None)


def fetch_web_context(query: str, max_chars: int = 700, timeout: float = 6.0) -> SearchResult:
    """Fetch grounded context for a search query using DuckDuckGo Instant + Wikipedia."""
    clean_q = clean_search_query(query)
    if not clean_q:
        return SearchResult(query="", context="", source="none", ok=False, error="Empty query")

    snippets: list[str] = []
    sources: list[str] = []
    errors: list[str] = []

    try:
        ddg = fetch_duckduckgo_instant(clean_q, timeout=timeout)
        if ddg:
            snippets.append(ddg)
            sources.append("DuckDuckGo")
    except Exception as exc:
        errors.append(f"DDG: {exc}")

    try:
        title, wiki = fetch_wikipedia_summary(clean_q, timeout=timeout)
        if wiki:
            # Avoid duplicating near-identical Wikipedia text already returned by DDG
            norm_wiki = wiki[:80].lower()
            if not any(norm_wiki in s.lower() for s in snippets):
                snippets.append(wiki)
                sources.append(f"Wikipedia ({title})" if title else "Wikipedia")
    except Exception as exc:
        errors.append(f"Wikipedia: {exc}")

    if not snippets:
        err_msg = "; ".join(errors) if errors else "No results found"
        return SearchResult(query=clean_q, context="", source="none", ok=False, error=err_msg)

    combined = clean_and_trim_text(" ".join(snippets), max_chars=max_chars)
    return SearchResult(
        query=clean_q,
        context=combined,
        source=" + ".join(sources),
        ok=True,
    )
