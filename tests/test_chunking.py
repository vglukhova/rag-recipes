"""Тесты нарезки текста на чанки."""

from app.chunker import chunk_document, chunk_text, run


def test_chunk_text_respects_max_size():
    text = "Первый абзац.\n\n" + "слово " * 300
    chunks = chunk_text(text, max_chars=500, overlap=60)
    assert chunks
    assert all(len(c) <= 500 for c in chunks)


def test_chunk_text_packs_short_paragraphs_together():
    text = "Шаг про тесто.\n\nШаг про начинку."
    chunks = chunk_text(text, max_chars=500, overlap=60)
    assert len(chunks) == 1
    assert "тесто" in chunks[0]
    assert "начинку" in chunks[0]


def test_chunk_text_overlap_between_chunks():
    para1 = "А" * 400
    para2 = "Б" * 400
    chunks = chunk_text(f"{para1}\n\n{para2}", max_chars=500, overlap=60)
    assert len(chunks) >= 2
    assert chunks[1].startswith(chunks[0][-60:])


def test_chunk_text_empty_input():
    assert chunk_text("") == []
    assert chunk_text("   \n\n  ") == []


def test_chunk_document_keeps_metadata():
    doc = {
        "doc_id": "7",
        "name": "Тестовый рецепт",
        "url": "https://example.com/7",
        "ingredients": "Мука, Вода",
        "text": "Короткий текст рецепта.",
    }
    chunks = chunk_document(doc)
    assert len(chunks) == 1
    assert chunks[0]["chunk_id"] == "7_0"
    assert chunks[0]["doc_id"] == "7"
    assert chunks[0]["name"] == "Тестовый рецепт"
    assert chunks[0]["url"] == "https://example.com/7"
    assert chunks[0]["ingredients"] == "Мука, Вода"


def test_run_creates_chunks_jsonl(tmp_path):
    docs = tmp_path / "documents.jsonl"
    docs.write_text(
        '{"doc_id": "0", "name": "A", "text": "Короткий текст."}\n',
        encoding="utf-8",
    )
    out = tmp_path / "chunks.jsonl"
    count = run(input_path=docs, output_path=out)
    assert count == 1
    assert out.exists()
    assert '"doc_id": "0"' in out.read_text(encoding="utf-8")
