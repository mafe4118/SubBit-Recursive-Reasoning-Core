"""Unit tests for src/web_search.py."""

from __future__ import annotations

from unittest.mock import patch

from src.web_search import (
    clean_and_trim_text,
    clean_search_query,
    extract_search_query,
    fetch_web_context,
)


def test_clean_search_query() -> None:
    assert clean_search_query("what is the hit video game hearts of iron 4?") == "hearts of iron 4"
    assert clean_search_query("Who is the famous person Albert Einstein?") == "Albert Einstein"
    assert clean_search_query("Grand Theft Auto VI") == "Grand Theft Auto VI"


def test_extract_search_query_variants() -> None:
    assert extract_search_query("<|search|>GTA 6 release date<|/search|>") == "GTA 6 release date"
    assert extract_search_query("Let me check: <|search|>  Mount Everest height  <|/search|>.") == "Mount Everest height"
    assert extract_search_query("<|search|>truncated query without end tag") == "truncated query without end tag"
    assert extract_search_query("No search tags here.") is None
    assert extract_search_query("<|search|>   <|/search|>") is None


def test_clean_and_trim_text_sentence_boundary() -> None:
    raw = "<b>First sentence.</b>  Second sentence about &amp; facts. Third very long sentence that goes way past the limit."
    trimmed = clean_and_trim_text(raw, max_chars=60)
    assert "<" not in trimmed and "&amp;" not in trimmed
    assert trimmed.endswith(".")
    assert len(trimmed) <= 60


def test_fetch_web_context_dedup_and_fallback() -> None:
    with (
        patch("src.web_search.fetch_duckduckgo_instant", return_value="Grand Theft Auto VI is an upcoming video game developed by Rockstar Games."),
        patch("src.web_search.fetch_wikipedia_summary", return_value=("Grand Theft Auto VI", "Grand Theft Auto VI is an upcoming video game developed by Rockstar Games. It is set in Leonida.")),
    ):
        res = fetch_web_context("GTA 6", max_chars=500)
        assert res.ok
        assert "Rockstar Games" in res.context
        assert "DuckDuckGo" in res.source

    with (
        patch("src.web_search.fetch_duckduckgo_instant", side_effect=OSError("offline")),
        patch("src.web_search.fetch_wikipedia_summary", return_value=("Mount Everest", "Mount Everest is Earth's highest mountain above sea level.")),
    ):
        res = fetch_web_context("Mount Everest", max_chars=500)
        assert res.ok
        assert "Mount Everest" in res.context
        assert "Wikipedia" in res.source

    with (
        patch("src.web_search.fetch_duckduckgo_instant", side_effect=OSError("net down")),
        patch("src.web_search.fetch_wikipedia_summary", side_effect=OSError("net down")),
    ):
        res = fetch_web_context("anything")
        assert not res.ok
        assert res.error is not None
