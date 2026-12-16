"""Camada 3: embeddings locais (sentence-transformers) com fallback hashing didático."""

from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np

from .config import Config
from .utils import strip_accents


class EmbedderError(RuntimeError):
    """Falha ao carregar ou executar o modelo de embeddings."""


class BaseEmbedder:
    backend: str = "base"
    model_name: str = "base"
    dim: int = 0
    query_prefix: str = ""
    passage_prefix: str = ""

    def encode_passages(self, texts: list[str]) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError

    def encode_query(self, text: str) -> np.ndarray:
        return self.encode_passages([text])[0]

    def info(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "model": self.model_name,
            "dim": int(self.dim),
            "query_prefix": self.query_prefix,
            "passage_prefix": self.passage_prefix,
        }


class SentenceTransformerEmbedder(BaseEmbedder):
    """Embeddings semânticos multilíngues (E5 por padrão), 100% locais após o download."""

    backend = "sentence_transformers"

    def __init__(
        self,
        model_id: str,
        model_dir: Path | None,
        device: str,
        batch_size: int,
        query_prefix: str,
        passage_prefix: str,
    ) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - depende do ambiente
            raise EmbedderError(
                "sentence-transformers não está instalado. Rode: pip install -r requirements/embeddings.txt"
            ) from exc
        source = str(model_dir) if model_dir and Path(model_dir).exists() else model_id
        try:
            self.model = SentenceTransformer(source, device=device, trust_remote_code=False)
        except Exception as exc:
            raise EmbedderError(
                f"Não foi possível carregar o modelo de embeddings '{source}': {exc}\n"
                "Verifique conexão/download (llm-lab download --embedding) ou use EMBEDDING_BACKEND=hashing."
            ) from exc
        self.model_name = model_id
        self.batch_size = int(batch_size)
        self.query_prefix = query_prefix
        self.passage_prefix = passage_prefix
        self.device = device
        dim = self.model.get_sentence_embedding_dimension()
        if dim is None:  # alguns modelos só informam após codificar
            dim = int(self.model.encode(["teste"], normalize_embeddings=True).shape[1])
        self.dim = int(dim)

    def _encode(self, texts: list[str], prefix: str) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        inputs = [f"{prefix}{t}" if prefix else t for t in texts]
        vectors = self.model.encode(
            inputs,
            batch_size=self.batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return np.asarray(vectors, dtype=np.float32)

    def encode_passages(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts, self.passage_prefix)


class HashingEmbedder(BaseEmbedder):
    """Embeddings por hashing de palavras/ngramas (didático, sem rede, qualidade inferior).

    Útil para testar o encanamento (testes automatizados, modo mock) sem baixar modelo.
    """

    backend = "hashing"

    def __init__(self, dim: int = 512, query_prefix: str = "", passage_prefix: str = "") -> None:
        if dim < 32:
            raise EmbedderError("hashing_dim deve ser >= 32.")
        self.dim = int(dim)
        self.model_name = f"hashing-{self.dim}"
        self.query_prefix = query_prefix
        self.passage_prefix = passage_prefix

    @staticmethod
    def _features(text: str) -> list[tuple[str, float]]:
        tokens = re.findall(r"[a-z0-9]+", strip_accents(text).lower())
        feats: list[tuple[str, float]] = [(tok, 1.0) for tok in tokens]
        feats.extend((f"{a}_{b}", 0.7) for a, b in zip(tokens, tokens[1:]))
        return feats

    def _encode_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        for feature, weight in self._features(text):
            digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
            value = int.from_bytes(digest, "little")
            idx = value % self.dim
            sign = 1.0 if (value >> 63) & 1 else -1.0
            vec[idx] += sign * weight
        # compressão logarítmica + normalização L2
        vec = np.sign(vec) * np.log1p(np.abs(vec))
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        return vec.astype(np.float32)

    def encode_passages(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.vstack([self._encode_one(t) for t in texts]).astype(np.float32)


_WARNED_AUTO_HASHING = False


def _resolve_backend(cfg: Config) -> str:
    global _WARNED_AUTO_HASHING
    backend = str(cfg.get("embeddings.backend", "auto")).strip().lower()
    if backend not in {"auto", "sentence_transformers", "hashing"}:
        raise EmbedderError(
            f"embeddings.backend inválido: {backend!r}. Use auto, sentence_transformers ou hashing."
        )
    if backend == "auto":
        try:
            import sentence_transformers  # noqa: F401

            return "sentence_transformers"
        except ImportError:
            if not _WARNED_AUTO_HASHING:
                _WARNED_AUTO_HASHING = True
                print(
                    "[aviso] sentence-transformers não instalado; embeddings.backend=auto caiu para "
                    "'hashing' (didático, qualidade semântica inferior). "
                    "Para uso real: pip install -r requirements/embeddings.txt && llm-lab index.",
                    file=sys.stderr,
                )
            return "hashing"
    return backend


def make_embedder(cfg: Config, meta: dict[str, Any] | None = None) -> BaseEmbedder:
    """Cria o embedder conforme a configuração ou o metadado do índice existente."""
    cfg_backend = _resolve_backend(cfg)
    if meta is not None:
        index_backend = str(meta.get("embedding_backend", ""))
        configured_raw = str(cfg.get("embeddings.backend", "auto")).strip().lower()
        if (
            configured_raw != "auto"
            and index_backend
            and configured_raw != index_backend
        ):
            raise EmbedderError(
                f"O índice foi construído com '{index_backend}', mas a configuração pede "
                f"'{configured_raw}'. Rode novamente: llm-lab index"
            )
        backend = index_backend or cfg_backend
    else:
        backend = cfg_backend

    e_cfg = cfg.get("embeddings")
    query_prefix = str(e_cfg.get("query_prefix", ""))
    passage_prefix = str(e_cfg.get("passage_prefix", ""))
    if backend == "hashing":
        dim = int((meta or {}).get("embedding_dim") or e_cfg.get("hashing_dim", 512))
        return HashingEmbedder(dim=dim, query_prefix="", passage_prefix="")
    model_id = str((meta or {}).get("embedding_model") or e_cfg.get("model_id", "intfloat/multilingual-e5-small"))
    model_dir_raw = e_cfg.get("model_dir")
    model_dir = cfg.path(model_dir_raw) if model_dir_raw else None
    device = str(e_cfg.get("device", "cpu"))
    if device == "auto":
        device = "cpu"
    return SentenceTransformerEmbedder(
        model_id=model_id,
        model_dir=model_dir,
        device=device,
        batch_size=int(e_cfg.get("batch_size", 32)),
        query_prefix=query_prefix,
        passage_prefix=passage_prefix,
    )
