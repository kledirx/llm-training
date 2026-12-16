"""Camada 3: índice vetorial local em disco (NumPy + JSONL), com busca por cosseno."""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .config import Config
from .constants import STOPWORDS_PT
from .embeddings import EmbedderError, make_embedder
from .prepare import load_chunks
from .utils import normalize_for_match, now_iso, read_json, read_jsonl, write_json, write_jsonl


class IndexNotFoundError(FileNotFoundError):
    """Índice ausente ou incompleto."""


@dataclass
class RetrievedChunk:
    chunk: dict[str, Any]
    score: float
    rank: int = 0
    dense_score: float | None = None
    bm25_score: float | None = None

    @property
    def citation_id(self) -> str:
        return f"S{self.rank + 1}"

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "id": self.citation_id,
            "chunk_id": self.chunk.get("chunk_id"),
            "doc_id": self.chunk.get("doc_id"),
            "title": self.chunk.get("title"),
            "source_path": self.chunk.get("source_path"),
            "source_type": self.chunk.get("source_type"),
            "page": self.chunk.get("page"),
            "segment": self.chunk.get("segment"),
            "score": round(float(self.score), 4),
            "chars": self.chunk.get("chars"),
            "text": self.chunk.get("text", ""),
        }
        if self.dense_score is not None:
            payload["dense_score"] = round(float(self.dense_score), 4)
        if self.bm25_score is not None:
            payload["bm25_score"] = round(float(self.bm25_score), 4)
        return payload


def lexical_tokens(text: str) -> list[str]:
    """Tokeniza texto para busca lexical (sem acento/pontuação e sem stopwords)."""
    all_tokens = normalize_for_match(text).split()
    filtered = [tok for tok in all_tokens if tok not in STOPWORDS_PT]
    return filtered or all_tokens


class BM25Index:
    """Índice lexical Okapi BM25 em memória para complementar a busca vetorial."""

    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.n_docs = len(texts)
        self.k1 = float(k1)
        self.b = float(b)
        self.postings: dict[str, list[tuple[int, int]]] = {}
        self.doc_lens = np.zeros(self.n_docs, dtype=np.float32)
        for doc_idx, text in enumerate(texts):
            tokens = lexical_tokens(text)
            self.doc_lens[doc_idx] = float(len(tokens))
            counts = Counter(tokens)
            for term, tf in counts.items():
                self.postings.setdefault(term, []).append((doc_idx, tf))
        self.avgdl = float(self.doc_lens.mean()) if self.n_docs > 0 else 0.0
        self.idf: dict[str, float] = {
            term: math.log(1.0 + (self.n_docs - len(docs) + 0.5) / (len(docs) + 0.5))
            for term, docs in self.postings.items()
        }

    def score(self, query: str) -> np.ndarray:
        scores = np.zeros(self.n_docs, dtype=np.float32)
        if self.n_docs == 0 or self.avgdl <= 0.0:
            return scores
        q_tokens = lexical_tokens(query)
        if not q_tokens:
            return scores
        for term in set(q_tokens):
            docs = self.postings.get(term)
            if not docs:
                continue
            idf = self.idf[term]
            for doc_idx, tf in docs:
                dl = float(self.doc_lens[doc_idx])
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl))
                scores[doc_idx] += idf * ((tf * (self.k1 + 1.0)) / denom)
        return scores


def chunks_hash(chunks: list[dict[str, Any]]) -> str:
    digest = hashlib.sha256()
    for chunk in chunks:
        digest.update(str(chunk.get("chunk_id", "")).encode("utf-8"))
        digest.update(b"\x00")
        digest.update(str(chunk.get("text", "")).encode("utf-8"))
        digest.update(b"\x01")
    return digest.hexdigest()


class VectorIndex:
    """Índice denso mínimo: matriz normalizada (N, D) + índice lexical BM25 opcional."""

    def __init__(self, chunks: list[dict[str, Any]], embeddings: np.ndarray, meta: dict[str, Any]):
        if len(chunks) != int(embeddings.shape[0]):
            raise ValueError("Número de chunks difere do número de embeddings.")
        self.chunks = chunks
        self.embeddings = embeddings.astype(np.float32, copy=False)
        self.meta = meta
        self._bm25: BM25Index | None = None

    @property
    def bm25(self) -> BM25Index:
        if self._bm25 is None:
            texts = [f"{c.get('title', '')}\n{c.get('text', '')}" for c in self.chunks]
            self._bm25 = BM25Index(texts)
        return self._bm25

    @property
    def dim(self) -> int:
        return int(self.embeddings.shape[1]) if self.embeddings.ndim == 2 else 0

    def _dense_scores(self, query_vector: np.ndarray) -> np.ndarray | None:
        q = np.asarray(query_vector, dtype=np.float32).reshape(-1)
        if q.shape[0] != self.dim:
            raise ValueError(
                f"Dimensão da consulta ({q.shape[0]}) difere do índice ({self.dim}). Reconstrua o índice."
            )
        if not self.chunks:
            return None
        norm = float(np.linalg.norm(q))
        if norm == 0:
            return None
        q = q / norm
        return self.embeddings @ q

    def search(self, query_vector: np.ndarray, top_k: int = 5, min_score: float = 0.0) -> list[RetrievedChunk]:
        if top_k <= 0:
            return []
        scores = self._dense_scores(query_vector)
        if scores is None:
            return []
        order = np.argsort(-scores, kind="stable")
        results: list[RetrievedChunk] = []
        for idx in order:
            score = float(scores[idx])
            if score < min_score:
                break
            results.append(
                RetrievedChunk(
                    chunk=self.chunks[int(idx)],
                    score=score,
                    rank=len(results),
                    dense_score=score,
                )
            )
            if len(results) >= top_k:
                break
        return results

    def search_hybrid(
        self,
        query_vector: np.ndarray,
        query_text: str,
        *,
        top_k: int = 5,
        min_score: float = 0.0,
        dense_weight: float = 0.7,
        bm25_weight: float = 0.3,
        rrf_k: int = 60,
    ) -> list[RetrievedChunk]:
        """Combina similaridade por cosseno e BM25 via Reciprocal Rank Fusion (RRF).

        O corte `min_score` continua aplicado à similaridade de cosseno densa.
        """
        if top_k <= 0:
            return []
        dense_scores = self._dense_scores(query_vector)
        if dense_scores is None:
            return []
        eligible = [i for i in range(len(self.chunks)) if float(dense_scores[i]) >= min_score]
        if not eligible:
            return []

        w_dense = max(0.0, float(dense_weight))
        w_bm25 = max(0.0, float(bm25_weight))
        k_rrf = max(1, int(rrf_k))
        if w_bm25 <= 0.0 or not (query_text or "").strip():
            return self.search(query_vector, top_k=top_k, min_score=min_score)

        bm25_scores = self.bm25.score(query_text)
        dense_order = np.argsort(-dense_scores, kind="stable")
        dense_rank = {int(idx): pos + 1 for pos, idx in enumerate(dense_order)}

        bm25_positive = [int(i) for i in np.argsort(-bm25_scores, kind="stable") if float(bm25_scores[i]) > 0.0]
        bm25_rank = {idx: pos + 1 for pos, idx in enumerate(bm25_positive)}

        max_rrf = (w_dense + w_bm25) / (k_rrf + 1.0)
        if max_rrf <= 0.0:
            max_rrf = 1.0

        scored: list[tuple[float, float, float, int]] = []
        for idx in eligible:
            d_score = float(dense_scores[idx])
            b_score = float(bm25_scores[idx])
            rrf = w_dense / (k_rrf + dense_rank[idx])
            if idx in bm25_rank:
                rrf += w_bm25 / (k_rrf + bm25_rank[idx])
            norm_score = float(rrf / max_rrf)
            scored.append((norm_score, d_score, b_score, idx))

        scored.sort(key=lambda item: (-item[0], -item[1], item[3]))
        results: list[RetrievedChunk] = []
        for rank, (norm_score, d_score, b_score, idx) in enumerate(scored[:top_k]):
            results.append(
                RetrievedChunk(
                    chunk=self.chunks[idx],
                    score=norm_score,
                    rank=rank,
                    dense_score=d_score,
                    bm25_score=b_score,
                )
            )
        return results

    @classmethod
    def load(cls, index_dir: Path) -> "VectorIndex":
        index_dir = Path(index_dir)
        chunks_path = index_dir / "chunks.jsonl"
        emb_path = index_dir / "embeddings.npy"
        meta_path = index_dir / "meta.json"
        missing = [p.name for p in (chunks_path, emb_path, meta_path) if not p.exists()]
        if missing:
            raise IndexNotFoundError(
                f"Índice incompleto/ausente em {index_dir} (faltando: {', '.join(missing)}).\n"
                "Rode primeiro: llm-lab index"
            )
        chunks = read_jsonl(chunks_path)
        embeddings = np.load(emb_path)
        meta = read_json(meta_path)
        return cls(chunks=chunks, embeddings=embeddings, meta=meta)

    def stats(self) -> dict[str, Any]:
        return {
            "chunks": len(self.chunks),
            "documents": len({c.get("doc_id") for c in self.chunks}),
            "dim": self.dim,
            "embedding_backend": self.meta.get("embedding_backend"),
            "embedding_model": self.meta.get("embedding_model"),
            "built_at": self.meta.get("built_at"),
        }


def build_index(cfg: Config) -> dict[str, Any]:
    """Gera embeddings de todos os chunks e grava o índice em artifacts/index."""
    chunks = load_chunks(cfg, "all")
    if not chunks:
        raise RuntimeError("Nenhum chunk disponível. Rode: llm-lab prepare")
    embedder = make_embedder(cfg)
    texts = [c["text"] for c in chunks]
    embeddings = embedder.encode_passages(texts)
    if embeddings.ndim != 2 or embeddings.shape[0] != len(chunks):
        raise RuntimeError("Formato inesperado de embeddings gerados.")
    index_dir = cfg.ensure_dir("paths.index_dir")
    configured_backend = str(cfg.get("embeddings.backend", "auto")).strip().lower()
    meta: dict[str, Any] = {
        "built_at": now_iso(),
        "chunks": len(chunks),
        "documents": len({c["doc_id"] for c in chunks}),
        "corpus_hash": chunks_hash(chunks),
        **embedder.info(),
        "embedding_configured": configured_backend,
        "embedding_fallback": configured_backend == "auto" and embedder.backend == "hashing",
        "embedding_backend": embedder.backend,
        "embedding_model": embedder.model_name,
        "embedding_dim": embedder.dim,
    }
    write_jsonl(index_dir / "chunks.jsonl", chunks)
    np.save(index_dir / "embeddings.npy", embeddings.astype(np.float32))
    write_json(index_dir / "meta.json", meta)
    return meta


def load_index(cfg: Config) -> VectorIndex:
    return VectorIndex.load(cfg.cfg_path("paths.index_dir"))


class Retriever:
    """Junta embedder de consulta + índice vetorial."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.index = load_index(cfg)
        self.embedder = make_embedder(cfg, meta=self.index.meta)
        if self.embedder.dim != self.index.dim:
            raise EmbedderError(
                f"Dimensão do embedder ({self.embedder.dim}) difere do índice ({self.index.dim}). "
                "Reconstrua o índice: llm-lab index"
            )

    @property
    def meta(self) -> dict[str, Any]:
        return self.index.meta

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        min_score: float | None = None,
    ) -> list[RetrievedChunk]:
        if top_k is None:
            top_k = int(self.cfg.get("retrieval.top_k", 5))
        if min_score is None:
            min_score = float(self.cfg.get("retrieval.min_score", 0.0))
        if not query or not query.strip():
            return []
        clean_query = query.strip()
        vector = self.embedder.encode_query(clean_query)
        mode = str(self.cfg.get("retrieval.mode", "hybrid")).strip().lower()
        if mode == "dense":
            return self.index.search(vector, top_k=int(top_k), min_score=float(min_score))
        if mode == "hybrid":
            return self.index.search_hybrid(
                vector,
                clean_query,
                top_k=int(top_k),
                min_score=float(min_score),
                dense_weight=float(self.cfg.get("retrieval.dense_weight", 0.7)),
                bm25_weight=float(self.cfg.get("retrieval.bm25_weight", 0.3)),
                rrf_k=int(self.cfg.get("retrieval.rrf_k", 60)),
            )
        raise ValueError(f"retrieval.mode inválido: {mode!r}. Use 'hybrid' ou 'dense'.")


def index_matches_chunks(cfg: Config, meta: dict[str, Any]) -> bool:
    """True se o índice foi construído com os chunks atuais."""
    try:
        chunks = load_chunks(cfg, "all")
    except FileNotFoundError:
        return False
    return meta.get("corpus_hash") == chunks_hash(chunks)
