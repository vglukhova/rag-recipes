"""Retrieval: TF-IDF индекс + поиск top-k по cosine similarity."""

import pickle
from pathlib import Path

import scipy.sparse
from sklearn.metrics.pairwise import cosine_similarity

from app.chunker import load_jsonl
from app.config import INDEX_CHUNKS_JSONL, MATRIX_NPZ, TOP_K, VECTORIZER_PKL

INDEX_HINT = "Запустите: uv run python scripts/build_index.py"


class Retriever:
    def __init__(
        self,
        vectorizer_path: Path = VECTORIZER_PKL,
        matrix_path: Path = MATRIX_NPZ,
        chunks_path: Path = INDEX_CHUNKS_JSONL,
    ) -> None:
        if not vectorizer_path.exists():
            raise FileNotFoundError(f"Индекс не найден: {vectorizer_path}. {INDEX_HINT}")
        if not matrix_path.exists():
            raise FileNotFoundError(f"Индекс не найден: {matrix_path}. {INDEX_HINT}")

        with vectorizer_path.open("rb") as f:
            self.vectorizer = pickle.load(f)
        self.matrix = scipy.sparse.load_npz(matrix_path)
        self.chunks = load_jsonl(chunks_path)

        if self.matrix.shape[0] != len(self.chunks):
            raise ValueError(
                f"Матрица ({self.matrix.shape[0]} строк) не совпадает "
                f"с числом чанков ({len(self.chunks)}). Пересоберите индекс. {INDEX_HINT}"
            )

    def search(self, query: str, k: int = TOP_K) -> list[dict]:
        """Возвращает top-k чанков с doc_id, name, score и текстом."""
        if not query.strip():
            return []

        k = min(k, len(self.chunks))
        query_vec = self.vectorizer.transform([query.strip()])
        scores = cosine_similarity(query_vec, self.matrix).flatten()

        return [
            {
                "chunk_id": self.chunks[idx]["chunk_id"],
                "doc_id": self.chunks[idx]["doc_id"],
                "name": self.chunks[idx]["name"],
                "url": self.chunks[idx].get("url", ""),
                "ingredients": self.chunks[idx].get("ingredients", ""),
                "text": self.chunks[idx]["text"],
                "score": float(scores[idx]),
            }
            for idx in scores.argsort()[::-1][:k]
        ]
