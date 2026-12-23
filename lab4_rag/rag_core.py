"""RAG-система по Конституции РФ: чанкинг, эмбеддинги, ChromaDB, реранкер, LLM.

Используется в ноутбуке lab4_rag.ipynb и в веб-приложении (app.py + ui.py).
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

import chromadb
import torch
from chromadb.config import Settings
from docx import Document
from sentence_transformers import CrossEncoder, SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"
CHROMA_DIR = BASE_DIR / "storage" / "chroma"
CHUNKS_PATH = DATA_DIR / "chunks.json"
DOCX_PATH = DATA_DIR / "constitutionrf.docx"

EMBED_MODEL_NAME = "BAAI/bge-m3"
RERANKER_NAME = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
LLM_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
COLLECTION_NAME = "constitution_rf"

MAX_CHARS = 900
OVERLAP_SENTENCES = 1
TOP_K_RETRIEVE = 10
TOP_K_RERANK = 3
RERANK_THRESHOLD = 0.0
NO_ANSWER_TEXT = "В предоставленных статьях Конституции РФ нет достаточной информации для ответа на этот вопрос."

ARTICLE_RE = re.compile(r"^Статья\s+(\d+(?:\.\d+)?)")
CHAPTER_RE = re.compile(r"^ГЛАВА\s+(\d+)", re.IGNORECASE)
SECTION_RE = re.compile(r"^РАЗДЕЛ\s+", re.IGNORECASE)
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[А-ЯЁA-Z0-9«\"(])")

SYSTEM_PROMPT = """Ты — помощник по Конституции Российской Федерации. Отвечай на вопрос пользователя, используя только приведённый текст статей. Не придумывай факты и не добавляй то, чего нет в тексте статей. Если ответа в тексте нет — скажи, что информации нет. Если вопрос не о Конституции РФ — вежливо откажись. Ссылайся на статью, например [Статья 81]."""


# ---------------------------------------------------------------------------
# 1. Загрузка и чанкирование Конституции
# ---------------------------------------------------------------------------
def parse_constitution(docx_path: Path = DOCX_PATH) -> tuple[list[dict[str, Any]], list[str], list[str]]:
    """Читает .docx и собирает статьи с метаданными (раздел, глава, номер статьи)."""
    doc = Document(str(docx_path))
    paragraphs = [re.sub(r"\s+", " ", p.text).strip() for p in doc.paragraphs]
    paragraphs = [p for p in paragraphs if p]

    articles: list[dict[str, Any]] = []
    preamble: list[str] = []
    appendix: list[str] = []
    section, chapter, chapter_title = None, None, ""
    pending_chapter_title = False
    current: dict[str, Any] | None = None
    seen_article = False

    def close_current() -> None:
        nonlocal current
        if current is not None:
            articles.append(current)
            current = None

    for text in paragraphs:
        art_match = ARTICLE_RE.match(text)
        if art_match:
            close_current()
            number = art_match.group(1)
            remainder = text[art_match.end():].strip(" .")
            current = {
                "article": f"Статья {number}",
                "article_num": number,
                "section": section or "",
                "chapter": chapter or "",
                "chapter_title": chapter_title,
                "paragraphs": [remainder] if remainder and not remainder.startswith("<*>") else [],
            }
            seen_article = True
            pending_chapter_title = False
            continue

        if SECTION_RE.match(text):
            close_current()
            section = text.title()
            chapter, chapter_title, pending_chapter_title = None, "", False
            continue

        chap_match = CHAPTER_RE.match(text)
        if chap_match:
            close_current()
            chapter = chap_match.group(1)
            after = text[chap_match.end():].strip(" .")
            if after:
                chapter_title, pending_chapter_title = after.rstrip("."), False
            else:
                chapter_title, pending_chapter_title = "", True
            continue

        if pending_chapter_title:
            chapter_title, pending_chapter_title = text.rstrip("."), False
            continue

        if current is not None:
            current["paragraphs"].append(text)
        elif not seen_article:
            preamble.append(text)
        else:
            appendix.append(text)

    close_current()
    return articles, preamble, appendix


def _units_from_paragraphs(paragraphs: list[str], max_chars: int) -> list[str]:
    """Режет слишком длинные абзацы на предложения/куски, чтобы каждый unit влезал в чанк."""
    units: list[str] = []
    for paragraph in paragraphs:
        paragraph = re.sub(r"\s+", " ", paragraph).strip()
        if not paragraph:
            continue
        if len(paragraph) <= max_chars:
            units.append(paragraph)
            continue
        pieces: list[str] = []
        for sentence in SENTENCE_SPLIT_RE.split(paragraph):
            sentence = sentence.strip()
            if not sentence:
                continue
            if len(sentence) <= max_chars:
                pieces.append(sentence)
            else:
                # Делим длинное предложение по словам на куски не длиннее max_chars
                buf = ""
                for word in sentence.split():
                    if buf and len(buf) + 1 + len(word) > max_chars:
                        pieces.append(buf)
                        buf = word
                    else:
                        buf = f"{buf} {word}".strip()
                if buf:
                    pieces.append(buf)
        units.extend(pieces)
    return units


def _pack_units(units: list[str], prefix: str, max_chars: int, overlap_sentences: int) -> list[str]:
    """Жадно упаковывает unit'ы в чанки с ограничением длины и перекрытием предложений."""
    if not units:
        return []
    chunks: list[str] = []
    current: list[str] = []

    def body_len(items: list[str]) -> int:
        return sum(len(x) for x in items) + max(0, len(items) - 1)

    for unit in units:
        if current and len(prefix) + 1 + body_len(current) + 1 + len(unit) > max_chars:
            chunks.append(f"{prefix} " + " ".join(current))
            overlap = current[-overlap_sentences:] if overlap_sentences > 0 else []
            if body_len(overlap) > max_chars * 0.4 or len(prefix) + 1 + body_len(overlap) + 1 + len(unit) > max_chars:
                overlap = []
            current = list(overlap)
        current.append(unit)
    if current:
        chunks.append(f"{prefix} " + " ".join(current))
    return chunks


def make_chunks(articles: list[dict[str, Any]], preamble: list[str], appendix: list[str],
                max_chars: int = MAX_CHARS, overlap_sentences: int = OVERLAP_SENTENCES) -> list[dict[str, Any]]:
    """Формирует чанки с метаданными: статья, глава, раздел, позиция, длина."""
    chunks: list[dict[str, Any]] = []

    # Преамбула
    prefix_pre = "Преамбула Конституции Российской Федерации."
    for k, text in enumerate(_pack_units(_units_from_paragraphs(preamble, max_chars), prefix_pre, max_chars, overlap_sentences)):
        chunks.append({
            "id": f"preamble-{k}", "text": text, "article": "Преамбула", "article_num": "0",
            "section": "Преамбула", "chapter": "", "chapter_title": "", "part": k, "n_chars": len(text),
        })

    # Статьи
    for art in articles:
        prefix = f"{art['article']}."
        units = _units_from_paragraphs(art["paragraphs"], max_chars)
        parts = _pack_units(units, prefix, max_chars, overlap_sentences)
        if not parts:
            parts = [prefix]
        safe_num = art["article_num"].replace(".", "_")
        for k, text in enumerate(parts):
            chunks.append({
                "id": f"art-{safe_num}-{k}", "text": text, "article": art["article"], "article_num": art["article_num"],
                "section": art["section"], "chapter": art["chapter"], "chapter_title": art["chapter_title"],
                "part": k, "n_chars": len(text),
            })

    # Заключительные и переходные положения (текст после последней статьи)
    if appendix:
        prefix_app = "Раздел второй. Заключительные и переходные положения."
        for k, text in enumerate(_pack_units(_units_from_paragraphs(appendix, max_chars), prefix_app, max_chars, overlap_sentences)):
            chunks.append({
                "id": f"appendix-{k}", "text": text, "article": "Раздел второй", "article_num": "138",
                "section": "Раздел Второй", "chapter": "", "chapter_title": "Заключительные и переходные положения",
                "part": k, "n_chars": len(text),
            })
    return chunks


def build_knowledge_chunks(rebuild: bool = False) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Парсит docx, сохраняет chunks.json и возвращает статистику."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if CHUNKS_PATH.exists() and not rebuild:
        chunks = json.loads(CHUNKS_PATH.read_text(encoding="utf-8"))
    else:
        articles, preamble, appendix = parse_constitution()
        chunks = make_chunks(articles, preamble, appendix)
        CHUNKS_PATH.write_text(json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8")

    articles_all = parse_constitution()
    arts, pre, app = articles_all
    stats = {
        "n_articles": len(arts),
        "n_chapters": len({(a["section"], a["chapter"], a["chapter_title"]) for a in arts if a["chapter"]}),
        "n_preamble_paragraphs": len(pre),
        "n_appendix_paragraphs": len(app),
        "n_chunks": len(chunks),
        "chunk_len_min": min(c["n_chars"] for c in chunks),
        "chunk_len_mean": round(sum(c["n_chars"] for c in chunks) / len(chunks), 1),
        "chunk_len_max": max(c["n_chars"] for c in chunks),
        "unique_articles_in_chunks": len({c["article"] for c in chunks}),
    }
    return chunks, stats


# ---------------------------------------------------------------------------
# 2. RAG-пайплайн
# ---------------------------------------------------------------------------
class RAGPipeline:
    """Ленивая загрузка моделей: эмбеддер → ChromaDB → реранкер → LLM."""

    def __init__(self, device: str | None = None, verbose: bool = True) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.verbose = verbose
        self.embedder: SentenceTransformer | None = None
        self.reranker: CrossEncoder | None = None
        self.tokenizer = None
        self.llm = None
        self.client = None
        self.collection = None
        self.chunks: list[dict[str, Any]] = []
        BASE_DIR.joinpath("storage").mkdir(exist_ok=True)
        RESULTS_DIR.mkdir(exist_ok=True)

    def _log(self, message: str) -> None:
        if self.verbose:
            print(message, flush=True)

    # --- модели ---
    def load_embedder(self) -> None:
        if self.embedder is None:
            self._log(f"Загрузка эмбеддера {EMBED_MODEL_NAME} ...")
            self.embedder = SentenceTransformer(EMBED_MODEL_NAME, device=self.device)

    def load_reranker(self) -> None:
        if self.reranker is None:
            self._log(f"Загрузка реранкера {RERANKER_NAME} ...")
            self.reranker = CrossEncoder(RERANKER_NAME, device=self.device, max_length=512)

    def load_llm(self) -> None:
        if self.llm is None:
            self._log(f"Загрузка LLM {LLM_NAME} ...")
            self.tokenizer = AutoTokenizer.from_pretrained(LLM_NAME)
            dtype = torch.float16 if self.device == "cuda" else torch.float32
            self.llm = AutoModelForCausalLM.from_pretrained(
                LLM_NAME, torch_dtype=dtype, device_map="auto" if self.device == "cuda" else None,
                low_cpu_mem_usage=True,
            )
            if self.device != "cuda":
                self.llm = self.llm.to(self.device)
            self.llm.eval()
            # Убираем sampling-параметры из generation_config, чтобы жадная генерация не выдавала предупреждений
            for attr in ("temperature", "top_p", "top_k"):
                if hasattr(self.llm.generation_config, attr):
                    setattr(self.llm.generation_config, attr, None)

    # --- индекс ---
    def build_index(self, rebuild: bool = False) -> dict[str, Any]:
        """Чанки → эмбеддинги → персистентная коллекция ChromaDB."""
        self.load_embedder()
        chunks, stats = build_knowledge_chunks(rebuild=rebuild or not CHUNKS_PATH.exists())
        self.chunks = chunks
        self.client = chromadb.PersistentClient(path=str(CHROMA_DIR), settings=Settings(anonymized_telemetry=False))
        existing_names = [c if isinstance(c, str) else c.name for c in self.client.list_collections()]
        need_build = rebuild or COLLECTION_NAME not in existing_names
        collection = None
        if not need_build:
            collection = self.client.get_collection(COLLECTION_NAME)
            if collection.count() != len(chunks):
                need_build = True
        if need_build:
            if COLLECTION_NAME in existing_names:
                self.client.delete_collection(COLLECTION_NAME)
            collection = self.client.create_collection(
                name=COLLECTION_NAME, metadata={"hnsw:space": "cosine", "description": "Constitution of the Russian Federation, article-level chunks"}
            )
            texts = [c["text"] for c in chunks]
            t0 = time.perf_counter()
            embeddings = self.embedder.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
            embed_sec = time.perf_counter() - t0
            metadatas = [{
                "article": c["article"], "article_num": str(c["article_num"]), "section": c["section"],
                "chapter": str(c["chapter"]), "chapter_title": c["chapter_title"], "part": int(c["part"]), "n_chars": int(c["n_chars"]),
            } for c in chunks]
            for start in range(0, len(chunks), 128):
                end = min(start + 128, len(chunks))
                collection.add(
                    ids=[c["id"] for c in chunks[start:end]],
                    documents=texts[start:end],
                    metadatas=metadatas[start:end],
                    embeddings=embeddings[start:end].tolist(),
                )
            stats["embedding_sec"] = round(embed_sec, 2)
        else:
            stats["embedding_sec"] = 0.0
        self.collection = collection
        stats["collection_count"] = collection.count()
        dim_fn = getattr(self.embedder, "get_embedding_dimension", None) or self.embedder.get_sentence_embedding_dimension
        stats["embedding_dim"] = int(dim_fn())
        stats["chroma_dir"] = str(CHROMA_DIR)
        return stats

    def connect_index(self) -> None:
        self.load_embedder()
        self.client = chromadb.PersistentClient(path=str(CHROMA_DIR), settings=Settings(anonymized_telemetry=False))
        self.collection = self.client.get_collection(COLLECTION_NAME)
        if not self.chunks:
            self.chunks = json.loads(CHUNKS_PATH.read_text(encoding="utf-8"))

    # --- поиск ---
    def retrieve(self, question: str, top_k: int = TOP_K_RETRIEVE) -> list[dict[str, Any]]:
        """Первый этап: плотный поиск по косинусной близости в ChromaDB."""
        if self.collection is None:
            self.connect_index()
        self.load_embedder()
        query_embedding = self.embedder.encode([question], normalize_embeddings=True, show_progress_bar=False)[0]
        n_results = min(top_k, self.collection.count())
        result = self.collection.query(
            query_embeddings=[query_embedding.tolist()], n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )
        candidates: list[dict[str, Any]] = []
        for rank, (chunk_id, doc, meta, distance) in enumerate(zip(
                result["ids"][0], result["documents"][0], result["metadatas"][0], result["distances"][0]), start=1):
            candidates.append({
                "id": chunk_id, "rank_dense": rank, "text": doc, "article": meta["article"],
                "chapter": meta["chapter"], "chapter_title": meta["chapter_title"], "section": meta["section"],
                "dense_distance": float(distance), "dense_score": float(1.0 - distance),
            })
        return candidates

    def rerank(self, question: str, candidates: list[dict[str, Any]], top_n: int = TOP_K_RERANK) -> list[dict[str, Any]]:
        """Второй этап: cross-encoder переранжирует кандидатов по паре (вопрос, чанк)."""
        if not candidates:
            return []
        self.load_reranker()
        pairs = [(question, c["text"]) for c in candidates]
        scores = self.reranker.predict(pairs, batch_size=16, show_progress_bar=False)
        for c, score in zip(candidates, scores):
            c["rerank_score"] = float(score)
        ranked = sorted(candidates, key=lambda x: x["rerank_score"], reverse=True)
        for new_rank, c in enumerate(ranked, start=1):
            c["rank_after_rerank"] = new_rank
        return ranked[:top_n]

    def retrieve_and_rerank(self, question: str, top_k: int = TOP_K_RETRIEVE, top_n: int = TOP_K_RERANK):
        t0 = time.perf_counter()
        candidates = self.retrieve(question, top_k=top_k)
        t_retrieve = time.perf_counter() - t0
        t1 = time.perf_counter()
        ranked = self.rerank(question, candidates, top_n=top_n)
        t_rerank = time.perf_counter() - t1
        return candidates, ranked, {"retrieve_sec": t_retrieve, "rerank_sec": t_rerank}

    # --- промпт и генерация ---
    @staticmethod
    def format_sources_for_prompt(sources: list[dict[str, Any]]) -> str:
        blocks = []
        for i, src in enumerate(sources, start=1):
            chapter = f"Глава {src['chapter']}. {src['chapter_title']}" if src.get("chapter") else (src.get("chapter_title") or src.get("section") or "")
            blocks.append(f"[{i}] Источник: {src['article']} ({chapter}).\nТекст: {src['text']}")
        return "\n\n".join(blocks)

    def build_messages(self, question: str, sources: list[dict[str, Any]]) -> list[dict[str, str]]:
        user_prompt = (
            f"Вопрос: {question}\n\n"
            f"Статьи Конституции Российской Федерации:\n{self.format_sources_for_prompt(sources)}\n\n"
            "Дай краткий точный ответ по тексту статей. В конце ответа обязательно укажи номер использованной статьи в квадратных скобках, например [Статья 81]."
        )
        return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_prompt}]

    def generate(self, question: str, sources: list[dict[str, Any]], max_new_tokens: int = 256) -> str:
        if self.llm is None:
            self.load_llm()
        messages = self.build_messages(question, sources)
        prompt_text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(prompt_text, return_tensors="pt").to(self.llm.device)
        with torch.no_grad():
            output_ids = self.llm.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=False, repetition_penalty=1.05,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    def answer(self, question: str, top_k: int = TOP_K_RETRIEVE, top_n: int = TOP_K_RERANK,
               include_candidates: bool = False, max_new_tokens: int = 256) -> dict[str, Any]:
        t0 = time.perf_counter()
        candidates, ranked, timings = self.retrieve_and_rerank(question, top_k=top_k, top_n=top_n)
        top_score = float(ranked[0]["rerank_score"]) if ranked else float("-inf")
        guard_triggered = (not ranked) or (top_score < RERANK_THRESHOLD)
        t1 = time.perf_counter()
        if guard_triggered:
            # Страховка от галлюцинаций: если реранкер не нашёл ни одного релевантного фрагмента,
            # не отдаём вопрос LLM, а сразу возвращаем отказ по инструкции.
            answer = NO_ANSWER_TEXT
            timings["generate_sec"] = 0.0
        else:
            # В LLM передаём только фрагменты, близкие по оценке к лучшему (не менее половины top-score):
            # это отсекает слаборелевантные статьи, которые сбивают компактную LLM с толку.
            relative_threshold = max(RERANK_THRESHOLD, 0.5 * top_score)
            context_sources = [s for s in ranked if s["rerank_score"] >= relative_threshold] or ranked[:1]
            answer = self.generate(question, context_sources, max_new_tokens=max_new_tokens)
            timings["generate_sec"] = time.perf_counter() - t1
        timings["total_sec"] = time.perf_counter() - t0
        result = {
            "question": question,
            "answer": answer,
            "guard_triggered": bool(guard_triggered),
            "top_rerank_score": round(top_score, 4),
            "rerank_threshold": RERANK_THRESHOLD,
            "context_articles": [s["article"] for s in ranked if (not guard_triggered) and s["rerank_score"] >= max(RERANK_THRESHOLD, 0.5 * top_score)],
            "sources": [{k: src[k] for k in ("article", "chapter", "chapter_title", "section", "text", "dense_score", "dense_distance", "rerank_score", "rank_dense", "rank_after_rerank")} for src in ranked],
            "timings": {k: round(float(v), 3) for k, v in timings.items()},
        }
        if include_candidates:
            result["candidates_dense"] = [{k: c[k] for k in ("article", "id", "dense_score", "dense_distance")} for c in candidates]
        return result

    def warm_up(self) -> "RAGPipeline":
        self.connect_index()
        self.load_reranker()
        self.load_llm()
        return self
