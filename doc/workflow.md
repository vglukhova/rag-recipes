# Workflow

## Цикл разработки

1. Взять итерацию из [tasklist.md](tasklist.md).
2. Написать/изменить код в `app/` или `scripts/`.
3. Прогнать проверку итерации (тест или check-скрипт).
4. Отметить итерацию в tasklist, закоммитить: `<область>: <что сделано>`.

## Команды

```bash
# Окружение
uv sync

# Скачивание данных (однократно; datasets.json уже в репозитории)
uv run python scripts/prepare_datasets.py

# Полная пересборка: ingest -> chunking -> TF-IDF
uv run python scripts/build_index.py

# Тесты
uv run pytest tests/ -v

# Ручные проверки
uv run python scripts/check_retrieval.py
uv run python scripts/check_generator.py

# Метрика качества retrieval
uv run python scripts/eval_retrieval.py

# UI
uv run streamlit run app/main.py
```

## Правила изменения данных

- Поменяли `data/raw/datasets.json` или `app/stopwords.py` -> обязательно
  пересобрать индекс (`build_index.py`), иначе retriever упадёт на
  несовпадении размеров или будет искать по старому словарю.
- `data/processed/` и `data/index/` руками не редактируются.

## Definition of Done итерации

- Проверка итерации проходит (тест или скрипт печатает ожидаемое).
- Тесты green: `uv run pytest tests/`.
- tasklist.md обновлён.

## Критерий готовности

Любой шаг pipeline воспроизводится одной командой из этого файла.
