"""Общая фикстура: мини-индекс из двух чанков, собранный как в build_index.py."""

import json
import pickle
from pathlib import Path

import pytest
import scipy.sparse
from sklearn.feature_extraction.text import TfidfVectorizer

CHUNKS = [
    {
        "chunk_id": "0_0",
        "doc_id": "0",
        "name": "Шарлотка с яблоками",
        "url": "https://example.com/0",
        "ingredients": "Яблоки, Мука, Сахар, Яйца",
        "text": "Ингредиенты: яблоки, мука, сахар, яйца. Шарлотка: взбить яйца с сахаром, добавить муку и яблоки, выпекать сорок минут.",
    },
    {
        "chunk_id": "1_0",
        "doc_id": "1",
        "name": "Борщ украинский",
        "url": "https://example.com/1",
        "ingredients": "Свёкла, Капуста, Картофель, Говядина",
        "text": "Ингредиенты: свёкла, капуста, картофель, говядина. Борщ: сварить бульон, добавить овощи, подавать со сметаной.",
    },
]


@pytest.fixture
def mini_index(tmp_path: Path) -> dict[str, Path]:
    chunks_path = tmp_path / "chunks.jsonl"
    with chunks_path.open("w", encoding="utf-8") as f:
        for chunk in CHUNKS:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    vectorizer = TfidfVectorizer()
    matrix = vectorizer.fit_transform([c["text"] for c in CHUNKS])

    vectorizer_path = tmp_path / "vectorizer.pkl"
    with vectorizer_path.open("wb") as f:
        pickle.dump(vectorizer, f)
    matrix_path = tmp_path / "matrix.npz"
    scipy.sparse.save_npz(matrix_path, matrix)

    return {
        "vectorizer_path": vectorizer_path,
        "matrix_path": matrix_path,
        "chunks_path": chunks_path,
    }
