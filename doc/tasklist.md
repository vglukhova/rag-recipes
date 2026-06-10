# Tasklist

Итерации повторяют порядок из rag-tutorial. Каждая итерация заканчивается
проверяемым результатом.

## Итерация 0 — каркас ✅
- [x] pyproject.toml (streamlit, scikit-learn, pytest), uv sync
- [x] структура: app/, scripts/, data/{raw,processed,index}, tests/, doc/
- Проверка: `uv sync` проходит без ошибок.

## Итерация 1 — данные ✅
- [x] `scripts/prepare_datasets.py`: 1000 рецептов Поварёнок.ру -> `data/raw/datasets.json`
- [x] формат: `{"datasets": [{"id", "name", "text", "ingredients", "url"}]}`
- Проверка: в datasets.json 1000 записей, есть русский текст.

## Итерация 2 — ingestion ✅
- [x] `scripts/ingest.py`: datasets.json -> documents.jsonl, очистка пробелов/переносов
- Проверка: `uv run python scripts/ingest.py` печатает число документов.

## Итерация 3 — chunking ✅
- [x] `app/chunker.py`: абзацы, max 500 символов, overlap 60, метаданные чанка
- Проверка: `uv run pytest tests/test_chunking.py`.

## Итерация 4 — индекс ✅
- [x] `scripts/build_index.py`: ingest + chunking + TF-IDF + сохранение артефактов
- [x] русские стоп-слова (`app/stopwords.py`) — без них предлоги дают ложные совпадения
- Проверка: в `data/index/` лежат vectorizer.pkl, matrix.npz, chunks.jsonl.

## Итерация 5 — retrieval ✅
- [x] `app/retriever.py`: top-k по cosine similarity, понятная ошибка без индекса
- Проверка: `uv run python scripts/check_retrieval.py`.

## Итерация 6 — demo-ответ ✅
- [x] `app/generator.py`: ответ из чанков выше MIN_SCORE, иначе отказ
- Проверка: `uv run python scripts/check_generator.py` — 3 ответа + 1 отказ.

## Итерация 7 — Streamlit UI ✅
- [x] `app/main.py`: вопрос -> фрагменты -> ответ -> источники (doc_id, score, текст)
- [x] улучшения UI: слайдер MIN_SCORE/top-k, подсветка слов запроса
- Проверка: `uv run streamlit run app/main.py`, demo-вопросы из sidebar.

## Итерация 8 — тесты и README ✅
- [x] 17 тестов: chunking, retrieval, generator
- [x] README с инструкцией запуска и demo-вопросами
- Проверка: `uv run pytest tests/ -v` — все green.

## Улучшения (сверх MVP) ✅
- [x] `scripts/eval_retrieval.py`: hit@3 на эталонном наборе вопросов
- [x] русские стоп-слова в TF-IDF (см. итерацию 4)
- Проверка: `uv run python scripts/eval_retrieval.py` печатает hit-rate.
