"""Скачивание исходных данных: рецепты Поварёнок.ру (dim/povarenok_10k, HuggingFace).

Источник открытый, авторизация не нужна. Результат: data/raw/datasets.json
в формате {"datasets": [{"id", "name", "text", "ingredients", "url"}, ...]}.
"""

import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import RAW_DATASETS

API = "https://datasets-server.huggingface.co/rows"
DATASET = "dim/povarenok_10k"
BATCH = 100  # максимум на один запрос rows API
TOTAL = 1000


def fetch_batch(offset: int, length: int) -> list[dict]:
    params = urllib.parse.urlencode(
        {
            "dataset": DATASET,
            "config": "default",
            "split": "train",
            "offset": offset,
            "length": length,
        }
    )
    with urllib.request.urlopen(f"{API}?{params}", timeout=60) as resp:
        payload = json.load(resp)
    return [r["row"] for r in payload["rows"]]


def to_item(idx: int, row: dict) -> dict:
    """Индексируемый текст = ингредиенты + полный текст рецепта."""
    ingredients = ", ".join(row.get("ingridients") or [])
    text = f"Ингредиенты: {ingredients}.\n\n{row['full_receipt_text'].strip()}"
    return {
        "id": idx,
        "name": row["title"].strip(),
        "text": text,
        "ingredients": ingredients,
        "url": row.get("link", ""),
    }


def main(total: int = TOTAL) -> None:
    items: list[dict] = []
    for offset in range(0, total, BATCH):
        rows = fetch_batch(offset, min(BATCH, total - offset))
        items.extend(to_item(len(items), row) for row in rows)
        print(f"Загружено {len(items)}/{total}")
        time.sleep(0.5)  # бережём публичный API

    RAW_DATASETS.parent.mkdir(parents=True, exist_ok=True)
    RAW_DATASETS.write_text(
        json.dumps({"datasets": items}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Сохранено {len(items)} записей -> {RAW_DATASETS}")


if __name__ == "__main__":
    main()
