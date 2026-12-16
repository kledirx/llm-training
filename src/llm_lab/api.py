"""Interface Web local (FastAPI + UI estática): /api/health, /api/chat e /.

A UI fica em app/web e não usa CDN nem serviços externos.
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import __version__
from .config import Config, load_config
from .embeddings import EmbedderError
from .llm import LLMError, make_llm_client
from .rag import RagEngine
from .utils import now_iso
from .vector_store import IndexNotFoundError, Retriever, index_matches_chunks

MAX_HISTORY_MESSAGES = 12
MAX_MESSAGE_CHARS = 4000
SOURCE_TEXT_PREVIEW_CHARS = 900


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=MAX_MESSAGE_CHARS)
    history: list[ChatMessage] = Field(default_factory=list, max_length=40)
    top_k: int | None = Field(default=None, ge=1, le=20)
    min_score: float | None = Field(default=None, ge=-1.0, le=1.0)


class _Services:
    """Carrega índice + embedder + LLM sob demanda e recarrega se o índice mudar."""

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self._lock = threading.Lock()
        self._retriever: Retriever | None = None
        self._llm: Any = None
        self._engine: RagEngine | None = None
        self._index_stamp: float | None = None

    def _get_llm(self) -> Any:
        if self._llm is None:
            self._llm = make_llm_client(self.cfg)
        return self._llm

    def llm(self) -> Any:
        with self._lock:
            return self._get_llm()

    def engine(self) -> RagEngine:
        index_meta = self.cfg.cfg_path("paths.index_dir") / "meta.json"
        stamp = index_meta.stat().st_mtime if index_meta.exists() else None
        with self._lock:
            if self._engine is None or stamp != self._index_stamp:
                self._retriever = Retriever(self.cfg)
                self._engine = RagEngine(self.cfg, self._retriever, self._get_llm())
                self._index_stamp = stamp
            return self._engine


def _index_status(cfg: Config) -> dict[str, Any]:
    index_dir = cfg.cfg_path("paths.index_dir")
    meta_path = index_dir / "meta.json"
    vector_path = index_dir / "embeddings.npy"
    info: dict[str, Any] = {"exists": False}
    if not (meta_path.exists() and vector_path.exists()):
        info["hint"] = "Construa o índice com: llm-lab index"
        return info
    try:
        from .utils import read_json

        meta = read_json(meta_path)
    except Exception as exc:
        info["error"] = f"metadados do índice ilegíveis: {exc}"
        return info
    info.update(
        {
            "exists": True,
            "chunks": meta.get("chunks"),
            "documents": meta.get("documents"),
            "embedding_backend": meta.get("embedding_backend"),
            "embedding_model": meta.get("embedding_model"),
            "embedding_fallback": bool(meta.get("embedding_fallback", False)),
            "didactic_embeddings": meta.get("embedding_backend") == "hashing",
            "built_at": meta.get("built_at"),
        }
    )
    try:
        info["stale"] = not index_matches_chunks(cfg, meta)
    except Exception:
        info["stale"] = None
    if info.get("stale"):
        info["warning"] = "Os chunks mudaram depois do índice. Rode: llm-lab index."
    return info


def _public_sources(raw_sources: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    sources = []
    for source in raw_sources or []:
        item = dict(source)
        text = str(item.get("text") or "")
        if len(text) > SOURCE_TEXT_PREVIEW_CHARS:
            item["text"] = text[:SOURCE_TEXT_PREVIEW_CHARS].rsplit(" ", 1)[0] + "…"
        sources.append(item)
    return sources


def _public_answer(payload: dict[str, Any]) -> dict[str, Any]:
    """Recorta textos longos das fontes para manter a resposta da API leve."""
    payload = dict(payload)
    payload["sources"] = _public_sources(payload.get("sources"))
    return payload


def _sse_event(name: str, data: dict[str, Any]) -> str:
    return f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _prepare_chat_request(request: ChatRequest, services: _Services) -> tuple[str, list[dict[str, str]], RagEngine]:
    message = " ".join(request.message.split())
    if not message:
        raise HTTPException(status_code=422, detail="A pergunta não pode estar vazia.")
    history = [
        {"role": msg.role, "content": msg.content.strip()[:MAX_MESSAGE_CHARS]}
        for msg in request.history[-MAX_HISTORY_MESSAGES:]
        if msg.role in {"user", "assistant"} and msg.content.strip()
    ]
    try:
        engine = services.engine()
    except IndexNotFoundError as exc:
        raise HTTPException(
            status_code=409,
            detail=f"{exc}\nColoque documentos em data/raw, rode llm-lab ingest, llm-lab prepare e llm-lab index.",
        ) from exc
    except EmbedderError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=409,
            detail=f"{exc}\nRode: llm-lab ingest && llm-lab prepare && llm-lab index",
        ) from exc
    return message, history, engine


def create_app(config_path: str | Path | None = None, root: str | Path | None = None) -> FastAPI:
    """Cria a aplicação FastAPI. Útil para `uvicorn` e para testes com TestClient."""
    cfg = load_config(config_path, root)
    web_dir = cfg.root / "app" / "web"
    app = FastAPI(title=str(cfg.get("web.title", "Laboratório de Modelo Local")), version=__version__)
    services = _Services(cfg)
    app.state.cfg = cfg
    app.state.services = services

    if web_dir.exists():
        app.mount("/static", StaticFiles(directory=str(web_dir)), name="static")

    @app.get("/", include_in_schema=False)
    def index() -> Any:
        index_path = web_dir / "index.html"
        if not index_path.exists():
            return JSONResponse(
                status_code=500,
                content={"detail": f"Interface web não encontrada em {index_path}."},
            )
        return FileResponse(index_path, media_type="text/html; charset=utf-8")

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        try:
            llm = services.llm()
            llm_health = llm.health()
        except Exception as exc:  # configuração inválida não deve derrubar o /health
            llm_health = {"reachable": False, "backend": cfg.get("llm.backend", "?"), "model": cfg.get("llm.model", "?"), "error": str(exc)}
        index_info = _index_status(cfg)
        return {
            "status": "ok",
            "time": now_iso(),
            "app": {"name": str(cfg.get("web.title")), "version": __version__},
            "index": index_info,
            "llm": llm_health,
            "config": {
                "llm_backend": cfg.get("llm.backend"),
                "llm_model": cfg.get("llm.model"),
                "embedding_backend": cfg.get("embeddings.backend"),
                "retrieval_top_k": cfg.get("retrieval.top_k"),
                "retrieval_min_score": cfg.get("retrieval.min_score"),
                "max_context_chars": cfg.get("llm.max_context_chars"),
            },
        }

    @app.post("/api/chat")
    def chat(request: ChatRequest) -> dict[str, Any]:
        message, history, engine = _prepare_chat_request(request, services)
        started = time.perf_counter()
        try:
            answer = engine.answer(
                message,
                top_k=request.top_k,
                min_score=request.min_score,
                history=history,
            )
        except LLMError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        payload = answer.to_dict()
        payload["elapsed_ms"] = round((time.perf_counter() - started) * 1000.0, 2)
        return _public_answer(payload)

    @app.post("/api/chat/stream")
    def chat_stream(request: ChatRequest) -> StreamingResponse:
        message, history, engine = _prepare_chat_request(request, services)
        started = time.perf_counter()

        def event_iter() -> Iterator[str]:
            try:
                for event in engine.answer_stream(
                    message,
                    top_k=request.top_k,
                    min_score=request.min_score,
                    history=history,
                ):
                    kind = event["type"]
                    if kind == "sources":
                        yield _sse_event(
                            "sources",
                            {
                                "sources": _public_sources(event.get("sources")),
                                "retrieval_query": event.get("retrieval_query"),
                            },
                        )
                    elif kind == "delta":
                        yield _sse_event("token", {"text": event["text"]})
                    elif kind == "done":
                        payload = event["answer"].to_dict()
                        payload["elapsed_ms"] = round((time.perf_counter() - started) * 1000.0, 2)
                        yield _sse_event("done", _public_answer(payload))
            except LLMError as exc:
                yield _sse_event("error", {"status": 503, "detail": str(exc)})
            except ValueError as exc:
                yield _sse_event("error", {"status": 422, "detail": str(exc)})
            except Exception as exc:
                yield _sse_event("error", {"status": 500, "detail": str(exc)})

        return StreamingResponse(
            event_iter(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return app


# Permite `uvicorn llm_lab.api:app` (usa LLM_LAB_CONFIG/LAB_ROOT ou configs/lab.yaml).
def _default_app() -> FastAPI:
    return create_app()


try:  # pragma: no cover - conveniência para uvicorn/servidores ASGI
    app = _default_app()
except Exception:  # pragma: no cover - configuração ausente só falha quando create_app for chamado
    app = None  # type: ignore[assignment]
