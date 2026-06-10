"""Тесты retrieval на изолированном мини-индексе (фикстура в conftest.py)."""

import pytest

from app.retriever import Retriever


def test_search_returns_k_results(mini_index):
    r = Retriever(**mini_index)
    assert len(r.search("яблоки", k=2)) == 2


def test_search_results_have_required_fields(mini_index):
    r = Retriever(**mini_index)
    results = r.search("шарлотка яблоки")
    assert results
    for hit in results:
        assert {"doc_id", "name", "text", "score", "url", "ingredients"} <= set(hit)
        assert isinstance(hit["score"], float)


def test_search_ranks_relevant_doc_first(mini_index):
    r = Retriever(**mini_index)
    results = r.search("шарлотка яблоки сахар", k=1)
    assert results[0]["doc_id"] == "0"
    assert results[0]["score"] > 0


def test_search_borscht_query_prefers_soup_doc(mini_index):
    r = Retriever(**mini_index)
    results = r.search("борщ свёкла бульон", k=1)
    assert results[0]["doc_id"] == "1"


def test_search_empty_query_returns_empty(mini_index):
    r = Retriever(**mini_index)
    assert r.search("") == []
    assert r.search("   ") == []


def test_missing_index_raises_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="build_index"):
        Retriever(
            vectorizer_path=tmp_path / "no.pkl",
            matrix_path=tmp_path / "no.npz",
            chunks_path=tmp_path / "no.jsonl",
        )
