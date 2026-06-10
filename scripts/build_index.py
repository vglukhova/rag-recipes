"""Сборка TF-IDF индекса: ingest + chunking + fit + сохранение артефактов."""

import pickle
import shutil
import sys
from pathlib import Path

import scipy.sparse
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from app.chunker import load_jsonl, run as chunk_run
from app.config import (
    CHUNKS_JSONL,
    DATA_INDEX,
    INDEX_CHUNKS_JSONL,
    MATRIX_NPZ,
    VECTORIZER_PKL,
)
from app.stopwords import RU_STOPWORDS
from ingest import run as ingest_run


def build_tfidf(texts: list[str]) -> tuple[TfidfVectorizer, scipy.sparse.csr_matrix]:
    vectorizer = TfidfVectorizer(stop_words=RU_STOPWORDS)
    matrix = vectorizer.fit_transform(texts)
    return vectorizer, matrix


def save_index(
    vectorizer: TfidfVectorizer,
    matrix: scipy.sparse.csr_matrix,
    chunks_path: Path = CHUNKS_JSONL,
) -> None:
    DATA_INDEX.mkdir(parents=True, exist_ok=True)
    with VECTORIZER_PKL.open("wb") as f:
        pickle.dump(vectorizer, f)
    scipy.sparse.save_npz(MATRIX_NPZ, matrix)
    shutil.copy2(chunks_path, INDEX_CHUNKS_JSONL)


def run() -> int:
    doc_count = ingest_run()
    chunk_count = chunk_run()

    chunks = load_jsonl(CHUNKS_JSONL)
    texts = [c["text"] for c in chunks]
    if not texts:
        raise ValueError("Нет чанков для индексации")

    vectorizer, matrix = build_tfidf(texts)
    save_index(vectorizer, matrix)
    print(f"Документов: {doc_count}, чанков: {chunk_count}, матрица: {matrix.shape}")
    return chunk_count


def main() -> None:
    run()
    print(f"Индекс сохранён -> {DATA_INDEX}")


if __name__ == "__main__":
    main()
