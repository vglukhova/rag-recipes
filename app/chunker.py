"""Нарезка документов на чанки: documents.jsonl -> chunks.jsonl."""

import json
from pathlib import Path

from app.config import CHUNK_MAX_CHARS, CHUNK_OVERLAP, CHUNKS_JSONL, DOCUMENTS_JSONL


def split_paragraphs(text: str) -> list[str]:
    """Текст -> список непустых абзацев."""
    return [p.strip() for p in text.split("\n\n") if p.strip()]


def hard_split(text: str, max_chars: int) -> list[str]:
    """Абзац длиннее лимита режется жёстко, по границе max_chars."""
    if len(text) <= max_chars:
        return [text]
    return [text[i : i + max_chars] for i in range(0, len(text), max_chars)]


def apply_overlap(chunks: list[str], overlap: int, max_chars: int) -> list[str]:
    """К каждому чанку, кроме первого, добавляется хвост предыдущего."""
    if overlap <= 0 or len(chunks) <= 1:
        return chunks
    result = [chunks[0]]
    for i in range(1, len(chunks)):
        prefix = chunks[i - 1][-overlap:]
        combined = prefix + chunks[i]
        if len(combined) > max_chars:
            combined = combined[:max_chars]
        result.append(combined)
    return result


def chunk_text(
    text: str,
    max_chars: int = CHUNK_MAX_CHARS,
    overlap: int = CHUNK_OVERLAP,
) -> list[str]:
    """Жадная упаковка абзацев в чанки до max_chars + overlap между чанками."""
    if not text.strip():
        return []

    chunks: list[str] = []
    buffer: list[str] = []

    def flush() -> None:
        if buffer:
            chunks.append("\n\n".join(buffer))
            buffer.clear()

    for para in split_paragraphs(text):
        for piece in hard_split(para, max_chars):
            candidate = "\n\n".join(buffer + [piece])
            if len(candidate) <= max_chars:
                buffer.append(piece)
            else:
                flush()
                buffer.append(piece)

    flush()
    return apply_overlap(chunks, overlap, max_chars)


def chunk_document(doc: dict) -> list[dict]:
    """Документ -> чанки с метаданными для индекса и показа источников."""
    return [
        {
            "chunk_id": f"{doc['doc_id']}_{i}",
            "doc_id": doc["doc_id"],
            "name": doc["name"],
            "url": doc.get("url", ""),
            "ingredients": doc.get("ingredients", ""),
            "text": text,
        }
        for i, text in enumerate(chunk_text(doc["text"]))
    ]


def load_jsonl(path: Path) -> list[dict]:
    records = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def write_jsonl(records: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def run(
    input_path: Path = DOCUMENTS_JSONL,
    output_path: Path = CHUNKS_JSONL,
) -> int:
    if not input_path.exists():
        raise FileNotFoundError(f"Не найден файл: {input_path}")

    all_chunks: list[dict] = []
    for doc in load_jsonl(input_path):
        all_chunks.extend(chunk_document(doc))

    write_jsonl(all_chunks, output_path)
    return len(all_chunks)


def main() -> None:
    count = run()
    print(f"Записано {count} чанков -> {CHUNKS_JSONL}")


if __name__ == "__main__":
    main()
