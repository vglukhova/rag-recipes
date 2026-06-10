"""Тесты demo-ответа и отказов (дополнительный модуль поверх образца)."""

from app.generator import ask, build_answer
from app.prompts import REFUSAL_EMPTY_QUESTION, REFUSAL_NO_CONTEXT
from app.retriever import Retriever


def test_ask_returns_answer_with_sources(mini_index):
    result = ask("шарлотка с яблоками", retriever=Retriever(**mini_index))
    assert result["sources"]
    assert result["sources"][0]["doc_id"] == "0"
    assert "doc_id=0" in result["answer"]


def test_ask_refuses_on_irrelevant_question(mini_index):
    result = ask("Какой курс доллара к рублю?", retriever=Retriever(**mini_index))
    assert result["answer"] == REFUSAL_NO_CONTEXT


def test_ask_refuses_on_empty_question():
    result = ask("   ")
    assert result["answer"] == REFUSAL_EMPTY_QUESTION
    assert result["sources"] == []


def test_build_answer_filters_by_min_score():
    hits = [
        {"doc_id": "0", "name": "A", "text": "релевантный", "score": 0.5},
        {"doc_id": "1", "name": "B", "text": "шум", "score": 0.01},
    ]
    answer = build_answer(hits, min_score=0.18)
    assert "релевантный" in answer
    assert "шум" not in answer


def test_build_answer_refuses_when_all_below_threshold():
    hits = [{"doc_id": "0", "name": "A", "text": "шум", "score": 0.02}]
    assert build_answer(hits, min_score=0.18) == REFUSAL_NO_CONTEXT
