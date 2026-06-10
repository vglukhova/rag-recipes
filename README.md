# RAG Recipes

Учебный RAG по кулинарным рецептам Поварёнок.ру: TF-IDF + demo-ответ с источниками.
Pipeline: данные → ingest → чанки → индекс → поиск → ответ.

Выполнено по образцу [MaratNotes/rag-tutorial](https://github.com/MaratNotes/rag-tutorial).

**Документы:** [идея](doc/00_project_idea.md) · [vision](doc/vision.md) · [конвенции](doc/conventions.md) · [tasklist](doc/tasklist.md) · [workflow](doc/workflow.md) · [данные](doc/DATA.md) · [улучшения](IMPROVEMENTS.md)

## Данные

1000 рецептов Поварёнок.ру из открытого датасета
[dim/povarenok_10k](https://huggingface.co/datasets/dim/povarenok_10k) (HuggingFace).
Индексируются ингредиенты + полный текст рецепта: 1000 документов → **3644 чанка**.
`data/raw/datasets.json` закоммичен — сеть для запуска не нужна.
Подробнее: [doc/DATA.md](doc/DATA.md).

## Требования

- Python 3.10+
- [uv](https://docs.astral.sh/uv/)

## Быстрый старт

```bash
# 1. Окружение
uv sync

# 2. Сборка индекса (ingest + chunking + TF-IDF)
uv run python scripts/build_index.py

# 3. Запуск UI
uv run streamlit run app/main.py
```

Откройте в браузере: http://localhost:8501

Вывод сборки индекса:

```
Документов: 1000, чанков: 3644, матрица: (3644, 17355)
Индекс сохранён -> data/index
```

## Demo-вопросы

Кнопки в sidebar приложения или поле ввода:

| Вопрос | Ожидание |
|--------|----------|
| **шарлотка с яблоками** | ответ, doc_id=274, score ≈ 0.38 |
| **блины на кефире** | ответ, doc_id=841, score ≈ 0.51 |
| **торт муравейник** | ответ, doc_id=3, score ≈ 0.27 |
| транспортный налог на автомобили | **отказ** (score = 0.000) |

Лог проверки (`uv run python scripts/check_generator.py`):

```
--- Demo 1: «шарлотка с яблоками» ---
[1] Шарлотка по-русски
doc_id=274, score=0.38 ...
Источников: 3

--- Demo 2: «блины на кефире» ---
[1] Блины на кефире "Ажурные"
doc_id=841, score=0.51 ...

--- Demo 3: «торт муравейник» ---
[1] Торт "Муравейник" классический
doc_id=3, score=0.27 ...

--- Negative: «транспортный налог на автомобили» ---
В базе рецептов не найдено релевантных фрагментов.
Ответить на этот вопрос по имеющимся данным невозможно.
```

## Проверки из консоли

```bash
# Тесты (17 штук)
uv run pytest tests/ -v

# Retrieval
uv run python scripts/check_retrieval.py

# Demo-ответы (3 ответа + 1 отказ)
uv run python scripts/check_generator.py

# Метрика качества retrieval (улучшение, см. IMPROVEMENTS.md)
uv run python scripts/eval_retrieval.py
```

Результат eval на эталонном наборе из 8 вопросов:

```
hit@3 = 6/8 = 0.75
средний ранг найденных = 1.17
```

## Структура проекта

```
rag-recipes/
├── app/
│   ├── config.py        # пути, TOP_K, размер чанка
│   ├── chunker.py       # нарезка: абзацы, max 500 симв., overlap 60
│   ├── stopwords.py     # русские стоп-слова для TF-IDF (улучшение)
│   ├── retriever.py     # TF-IDF + cosine top-k
│   ├── generator.py     # demo-ответ или отказ по MIN_SCORE
│   ├── prompts.py       # правила и тексты отказов
│   └── main.py          # Streamlit UI (слайдеры порога/top-k, подсветка)
├── scripts/
│   ├── prepare_datasets.py  # скачивание 1000 рецептов (HF rows API)
│   ├── ingest.py
│   ├── build_index.py
│   ├── check_retrieval.py
│   ├── check_generator.py
│   └── eval_retrieval.py    # hit@k на gold-наборе
├── data/
│   ├── raw/datasets.json    # 1000 записей (закоммичен)
│   ├── eval/gold_questions.json
│   ├── processed/           # documents.jsonl, chunks.jsonl (генерируются)
│   └── index/               # vectorizer.pkl, matrix.npz (генерируются)
├── tests/                   # 17 тестов: chunking, retrieval, generator
├── doc/                     # 5 документов планирования + DATA.md
└── homework/SUBMISSION.md
```

## Пересборка индекса

После изменения `data/raw/datasets.json` или `app/stopwords.py`:

```bash
uv run python scripts/build_index.py
```

## Ограничения MVP

- Поиск по **словам** (TF-IDF), не по смыслу и без лемматизации:
  «как испечь **шарлотку**» не находит документ со словом «шарлотка»
  (см. промахи в eval).
- Demo-режим: ответ собирается из найденных чанков, без внешней LLM.
- Статический срез данных: 1000 рецептов, автообновления нет.

Направления и план улучшений: [IMPROVEMENTS.md](IMPROVEMENTS.md).
