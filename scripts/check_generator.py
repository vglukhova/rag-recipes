"""Ручная проверка demo-ответа: 3 рабочих вопроса + 1 negative."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.generator import ask
from app.retriever import Retriever


def show(label: str, question: str, retriever) -> None:
    print(f"\n{'=' * 70}\n--- {label}: «{question}» ---")
    result = ask(question, retriever=retriever)
    print(f"Ответ:\n{result['answer'][:600]}")
    print(f"\nИсточников: {len(result['sources'])}")
    for i, src in enumerate(result["sources"], 1):
        print(f"  [{i}] doc_id={src['doc_id']}, score={src['score']:.4f}, {src['name'][:60]}")


if __name__ == "__main__":
    r = Retriever()
    show("Demo 1", "шарлотка с яблоками", r)
    show("Demo 2", "блины на кефире", r)
    show("Demo 3", "торт муравейник", r)
    show("Negative (ожидается отказ)", "транспортный налог на автомобили", r)
