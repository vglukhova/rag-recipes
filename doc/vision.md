# Vision: архитектура RAG Recipes

## Pipeline

```
datasets.json (1000 рецептов)
      │  scripts/ingest.py        — нормализация текста
      ▼
documents.jsonl
      │  app/chunker.py           — нарезка: абзацы, max 500 символов, overlap 60
      ▼
chunks.jsonl
      │  scripts/build_index.py   — TF-IDF (русские стоп-слова) + сохранение
      ▼
vectorizer.pkl + matrix.npz + chunks.jsonl (data/index/)
      │  app/retriever.py         — cosine similarity, top-k
      ▼
top-k чанков со score
      │  app/generator.py         — фильтр по MIN_SCORE, сборка ответа или отказ
      ▼
ответ + источники (app/main.py — Streamlit UI)
```

## Компоненты

| Компонент | Файл | Ответственность |
|---|---|---|
| Конфиг | `app/config.py` | пути, TOP_K=3, CHUNK_MAX_CHARS=500, CHUNK_OVERLAP=60 |
| Загрузка данных | `scripts/prepare_datasets.py` | HuggingFace rows API -> `datasets.json` |
| Ingest | `scripts/ingest.py` | очистка текста, `documents.jsonl` |
| Chunking | `app/chunker.py` | абзацы -> чанки с overlap |
| Стоп-слова | `app/stopwords.py` | русские служебные слова для TF-IDF |
| Индекс | `scripts/build_index.py` | TF-IDF (sklearn), сохранение pkl/npz |
| Retrieval | `app/retriever.py` | top-k по cosine similarity |
| Generation | `app/generator.py` | demo-ответ, отказ при score < MIN_SCORE |
| UI | `app/main.py` | Streamlit: вопрос, фрагменты, ответ, источники |
| Eval | `scripts/eval_retrieval.py` | hit@k на эталонных вопросах |

## Ключевые решения

1. **TF-IDF, не embeddings** — без GPU и тяжёлых зависимостей; честное ограничение MVP.
2. **Русские стоп-слова** — без них запрос «налог **на** автомобили» находил
   торт из-за частого предлога «на» в тексте рецепта; со стоп-словами
   нерелевантные запросы дают score 0.
3. **Ингредиенты в индексируемом тексте** — каждый документ начинается строкой
   «Ингредиенты: …», поэтому поиск по продуктам работает наравне с поиском по названию.
4. **Отказ по порогу** — `MIN_SCORE = 0.18`: ниже порога ответ не собирается.
5. **Файловый индекс** — pkl + npz; пересборка одной командой.

## Критерий готовности

Схема pipeline согласована с кодом: каждый блок схемы — конкретный файл.
