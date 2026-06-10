"""Ручная проверка retrieval: запрос -> top-k с doc_id и score."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.retriever import Retriever

QUERIES = [
    ("шарлотка с яблоками", "слова есть в рецептах -> score заметно выше нуля"),
    ("транспортный налог", "слов нет в рецептах -> score = 0"),
    ("фывапролджэ", "бессмысленный запрос -> score около нуля, top-k всё равно вернётся"),
]


def main() -> None:
    print("=== Проверка Retriever ===\n")
    r = Retriever()
    print(f"OK: индекс загружен, чанков: {len(r.chunks)}\n")

    for query, hint in QUERIES:
        print(f"Запрос: «{query}»  (ожидание: {hint})")
        for i, hit in enumerate(r.search(query, k=3), 1):
            preview = hit["text"][:100].replace("\n", " ")
            print(f"  [{i}] doc_id={hit['doc_id']}, score={hit['score']:.4f}: {preview}...")
        print()


if __name__ == "__main__":
    main()
