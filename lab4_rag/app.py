"""FastAPI-приложение RAG-системы по Конституции РФ."""
from __future__ import annotations

from contextlib import asynccontextmanager
from functools import lru_cache
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

try:  # запуск как пакета: uvicorn lab4_rag.app:app
    from .rag_core import (EMBED_MODEL_NAME, LLM_NAME, RERANKER_NAME, TOP_K_RERANK,
                           TOP_K_RETRIEVE, RAGPipeline)
except ImportError:  # запуск из папки lab4_rag: uvicorn app:app
    from rag_core import (EMBED_MODEL_NAME, LLM_NAME, RERANKER_NAME, TOP_K_RERANK,
                          TOP_K_RETRIEVE, RAGPipeline)


@lru_cache(maxsize=1)
def get_pipeline() -> RAGPipeline:
    """Один экземпляр пайплайна на процесс: модели загружаются лениво один раз."""
    pipeline = RAGPipeline(verbose=True)
    pipeline.warm_up()
    return pipeline


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Прогреваем модели при старте сервера, чтобы первый запрос не ждал загрузки.
    try:
        get_pipeline()
    except Exception as exc:  # сервер всё равно поднимется, /health покажет ошибку
        print(f"[startup] Не удалось прогреть пайплайн: {exc}", flush=True)
    yield


app = FastAPI(
    title="RAG по Конституции Российской Федерации",
    description="Поиск по статьям Конституции РФ: BGE-M3 + ChromaDB + cross-encoder reranker + Qwen2.5-1.5B-Instruct.",
    version="1.0.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"],
)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=1000, description="Вопрос пользователя")
    top_k: int = Field(TOP_K_RETRIEVE, ge=1, le=20, description="Сколько кандидатов достаёт векторный поиск")
    top_n: int = Field(TOP_K_RERANK, ge=1, le=10, description="Сколько фрагментов оставляет реранкер")


class Source(BaseModel):
    article: str
    chapter: str
    chapter_title: str
    section: str
    text: str
    dense_score: float
    dense_distance: float
    rerank_score: float
    rank_dense: int
    rank_after_rerank: int


class AskResponse(BaseModel):
    question: str
    answer: str
    guard_triggered: bool
    top_rerank_score: float
    rerank_threshold: float
    context_articles: list[str]
    sources: list[Source]
    timings: dict[str, float]


@app.get("/")
def root() -> dict[str, Any]:
    return {
        "service": "RAG по Конституции РФ",
        "docs": "/docs",
        "health": "/health",
        "ask": "POST /ask  JSON: {\"question\": \"...\"}",
    }


@app.get("/health")
def health() -> dict[str, Any]:
    try:
        pipeline = get_pipeline()
        return {
            "status": "ok",
            "collection_count": pipeline.collection.count(),
            "embedding_model": EMBED_MODEL_NAME,
            "reranker_model": RERANKER_NAME,
            "llm": LLM_NAME,
            "device": str(pipeline.device),
        }
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Pipeline is not ready: {exc}") from exc


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    question = request.question.strip()
    if len(question) < 2:
        raise HTTPException(status_code=422, detail="Слишком короткий вопрос")
    try:
        result = get_pipeline().answer(question, top_k=request.top_k, top_n=request.top_n)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Ошибка RAG-пайплайна: {exc}") from exc
    return AskResponse(**result)


if __name__ == "__main__":
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)
