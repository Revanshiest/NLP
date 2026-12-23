"""Streamlit-интерфейс для RAG-системы по Конституции РФ (обращается к FastAPI)."""
from __future__ import annotations

import os

import requests
import streamlit as st

API_URL = os.getenv("RAG_API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="RAG по Конституции РФ", page_icon="⚖️", layout="wide")

EXAMPLES = [
    "Сколько лет нужно прожить в России кандидату в президенты?",
    "Какие права гарантирует статья 22 каждому человеку?",
    "Кто осуществляет правосудие в Российской Федерации?",
    "Кому гарантируется свобода совести?",
    "С какого возраста можно стать депутатом Государственной Думы?",
    "Расскажи анекдот про программиста",
]

if "question" not in st.session_state:
    st.session_state.question = ""
if "last_result" not in st.session_state:
    st.session_state.last_result = None
if "last_error" not in st.session_state:
    st.session_state.last_error = None


def set_example(text: str) -> None:
    st.session_state.question = text


def run_query(text: str) -> None:
    st.session_state.last_error = None
    st.session_state.last_result = None
    try:
        response = requests.post(
            f"{API_URL}/ask",
            json={"question": text, "top_k": 10, "top_n": 3},
            timeout=600,
        )
        response.raise_for_status()
        st.session_state.last_result = response.json()
    except Exception as exc:  # noqa: BLE001
        st.session_state.last_error = f"Не удалось получить ответ от API {API_URL}: {exc}"


with st.sidebar:
    st.header("О системе")
    st.markdown(
        "**RAG по Конституции РФ**\n\n"
        "- Эмбеддинги: `BAAI/bge-m3`\n"
        "- Векторная БД: **ChromaDB** (локально)\n"
        "- Реранкер: `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`\n"
        "- LLM: `Qwen/Qwen2.5-1.5B-Instruct`\n"
        "- API: **FastAPI** (`/ask`)\n"
        "- UI: **Streamlit**"
    )
    st.divider()
    st.caption(f"API: {API_URL}")
    try:
        health = requests.get(f"{API_URL}/health", timeout=180).json()
        st.success(f"API доступен · фрагментов в базе: {health.get('collection_count', '—')}")
    except Exception as exc:  # noqa: BLE001
        st.error(f"API недоступен: {exc}")

st.title("⚖️ RAG-система по Конституции Российской Федерации")
st.markdown(
    "Задайте вопрос по Конституции РФ. Система найдёт релевантные статьи в векторной базе, "
    "переранжирует их cross-encoder'ом и попросит LLM ответить **только по тексту найденных статей**."
)

st.subheader("Примеры вопросов")
cols = st.columns(2)
for i, example in enumerate(EXAMPLES):
    cols[i % 2].button(example, key=f"example_{i}", on_click=set_example, args=(example,), use_container_width=True)

with st.form("ask_form"):
    question = st.text_area(
        "Ваш вопрос", key="question", height=100,
        placeholder="Например: Какие права гарантирует статья 22 каждому человеку?",
    )
    submitted = st.form_submit_button("Найти ответ", type="primary")

if submitted:
    if not question or len(question.strip()) < 2:
        st.warning("Введите вопрос (минимум 2 символа).")
    else:
        with st.spinner("Ищу статьи, переранжирую фрагменты и генерирую ответ…"):
            run_query(question.strip())

if st.session_state.last_error:
    st.error(st.session_state.last_error)

result = st.session_state.last_result
if result:
    st.divider()
    st.subheader("Ответ")
    if result.get("guard_triggered"):
        st.warning(
            "Реранкер не нашёл достаточно релевантных статей (оценка ниже порога), "
            "поэтому LLM не вызывалась — сработала защита от галлюцинаций."
        )
    st.markdown(result["answer"])

    t = result.get("timings", {})
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Всего, с", f"{t.get('total_sec', 0):.2f}")
    m2.metric("Поиск + реранк, с", f"{t.get('retrieve_sec', 0) + t.get('rerank_sec', 0):.2f}")
    m3.metric("Генерация, с", f"{t.get('generate_sec', 0):.2f}")
    m4.metric("Top rerank score", f"{result.get('top_rerank_score', 0):.2f}")

    st.subheader("Найденные источники")
    st.caption("Показаны все кандидаты, переранжированные cross-encoder'ом: статья, глава, оценка реранкера и плотного поиска.")
    for i, src in enumerate(result.get("sources", []), start=1):
        chapter = f"Глава {src['chapter']}. {src['chapter_title']}" if src.get("chapter") else (src.get("chapter_title") or src.get("section") or "")
        used = " ✅ использован в контексте LLM" if src.get("article") in result.get("context_articles", []) else ""
        title = f"{i}. {src['article']} · {chapter} · rerank={src['rerank_score']:.2f} · dense={src['dense_score']:.2f}{used}"
        with st.expander(title, expanded=(i == 1)):
            st.write(src["text"])
else:
    st.info("Выберите пример или введите свой вопрос и нажмите «Найти ответ».")
