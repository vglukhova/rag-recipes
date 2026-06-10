"""Оценка качества retrieval: hit@k на эталонном наборе вопросов.

Реализованное улучшение (IMPROVEMENTS.md, п. 7): вместо ручной проверки —
автоматическая метрика. Для каждого вопроса известен ожидаемый doc_id;
считаем долю вопросов, где он попал в top-k (hit@k), и средний ранг.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.retriever import Retriever

GOLD_PATH = ROOT / "data" / "eval" / "gold_questions.json"


def evaluate(retriever: Retriever, gold: list[dict], k: int = 3) -> dict:
    hits = 0
    ranks = []
    details = []
    for item in gold:
        results = retriever.search(item["question"], k=k)
        found_ids = [r["doc_id"] for r in results]
        hit = item["doc_id"] in found_ids
        rank = found_ids.index(item["doc_id"]) + 1 if hit else None
        hits += hit
        if rank:
            ranks.append(rank)
        details.append({"question": item["question"], "hit": hit, "rank": rank})

    return {
        "k": k,
        "total": len(gold),
        "hits": hits,
        "hit_rate": hits / len(gold) if gold else 0.0,
        "mean_rank": sum(ranks) / len(ranks) if ranks else None,
        "details": details,
    }


def main() -> None:
    if not GOLD_PATH.exists():
        raise FileNotFoundError(f"Нет эталонного набора: {GOLD_PATH}")

    gold = json.loads(GOLD_PATH.read_text(encoding="utf-8"))["questions"]
    report = evaluate(Retriever(), gold, k=3)

    print(f"=== Eval retrieval: hit@{report['k']} ===")
    for d in report["details"]:
        status = f"hit, rank={d['rank']}" if d["hit"] else "MISS"
        print(f"  [{status:>12}] {d['question']}")
    print(f"\nhit@{report['k']} = {report['hits']}/{report['total']} = {report['hit_rate']:.2f}")
    if report["mean_rank"]:
        print(f"средний ранг найденных = {report['mean_rank']:.2f}")


if __name__ == "__main__":
    main()
