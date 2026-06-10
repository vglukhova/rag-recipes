"""Streamlit UI: вопрос -> найденные фрагменты -> ответ -> источники."""

import re

import streamlit as st

from app.config import INDEX_CHUNKS_JSONL, MATRIX_NPZ, TOP_K, VECTORIZER_PKL
from app.generator import ask
from app.prompts import MIN_SCORE
from app.retriever import Retriever

DEMO_QUESTIONS = [
    "шарлотка с яблоками",
    "блины на кефире",
    "торт муравейник",
    "транспортный налог на автомобили",
]


def index_exists() -> bool:
    return all(p.exists() for p in (VECTORIZER_PKL, MATRIX_NPZ, INDEX_CHUNKS_JSONL))


@st.cache_resource
def load_retriever() -> Retriever:
    return Retriever()


def highlight(text: str, query: str) -> str:
    """Подсвечивает в тексте слова запроса (улучшение поверх MVP)."""
    words = [w for w in re.findall(r"\w+", query.lower()) if len(w) > 2]
    if not words:
        return text
    pattern = re.compile(
        r"\b(" + "|".join(re.escape(w) for w in words) + r")\w*", re.IGNORECASE
    )
    return pattern.sub(lambda m: f"**:orange[{m.group(0)}]**", text)


def render_chunk(i: int, src: dict, query: str, expanded: bool) -> None:
    label = f"[{i}] doc_id={src['doc_id']} · score={src['score']:.4f}"
    with st.expander(label, expanded=expanded):
        st.markdown(f"**{src['name']}**")
        if src.get("url"):
            st.caption(src["url"])
        st.markdown(highlight(src["text"], query))


def render_hits(title: str, sources: list[dict], query: str, min_score: float, expand_relevant: bool) -> None:
    st.subheader(title)
    if not sources:
        st.info("Ничего не найдено.")
        return
    for i, src in enumerate(sources, 1):
        expanded = expand_relevant and src["score"] >= min_score
        render_chunk(i, src, query, expanded)


def main() -> None:
    st.set_page_config(page_title="RAG Recipes", layout="wide")
    st.title("RAG Recipes")
    st.caption("Учебный RAG по рецептам Поварёнок.ру: TF-IDF + demo-ответ с источниками")

    if not index_exists():
        st.error(
            "Индекс не собран. Сначала выполните:\n\n"
            "`uv run python scripts/build_index.py`"
        )
        st.stop()

    st.sidebar.header("Demo-вопросы")
    for q in DEMO_QUESTIONS:
        if st.sidebar.button(q, use_container_width=True):
            st.session_state["question"] = q

    st.sidebar.header("Параметры")
    min_score = st.sidebar.slider(
        "Порог релевантности (MIN_SCORE)", 0.0, 0.6, MIN_SCORE, 0.01
    )
    top_k = st.sidebar.slider("top-k фрагментов", 1, 10, TOP_K)

    question = st.text_input("Ваш вопрос", key="question")

    if st.button("Спросить", type="primary"):
        if not question.strip():
            st.warning("Введите вопрос.")
            st.stop()

        with st.spinner("Поиск..."):
            result = ask(
                question.strip(),
                k=top_k,
                retriever=load_retriever(),
                min_score=min_score,
            )

        render_hits(
            "Найденные фрагменты (top-k)",
            result["sources"],
            question,
            min_score,
            expand_relevant=True,
        )

        st.subheader("Ответ")
        st.text(result["answer"])

        render_hits("Источники", result["sources"], question, min_score, expand_relevant=False)


if __name__ == "__main__":
    main()
