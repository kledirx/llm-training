"""Camada de geração (RAG): recupera trechos e responde com citações e abstenção."""

from __future__ import annotations

import re
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

from .config import Config
from .constants import NO_ANSWER_TEXT, STOPWORDS_PT
from .llm import BaseLLMClient, LLMError, is_refusal_text
from .prompts import load_prompt, render_prompt
from .utils import normalize_for_match
from .vector_store import RetrievedChunk, Retriever

_CITATION_RE = re.compile(r"\[S(\d+)\]")
_FOLLOWUP_RE = re.compile(
    r"(?:^(?:e|mas|entao|tambem|sobre)\b|"
    r"\b(?:isso|isto|disso|disto|nisso|nisto|nesse|nessa|nesses|nessas|"
    r"nele|nela|neles|nelas|dele|dela|deles|delas|anterior|acima|"
    r"citado|citada|mencionado|mencionada|mesmo|mesma)\b)"
)
_INTERROGATIVES_PT = {"qual", "quais", "como", "quando", "onde", "quanto", "quantos", "quantas", "quem", "porque"}


def parse_citations(answer: str, n_sources: int) -> dict[str, Any]:
    """Extrai citações [S#] e separa as válidas das inexistentes."""
    seen: list[int] = []
    invalid: list[int] = []
    for match in _CITATION_RE.finditer(answer or ""):
        num = int(match.group(1))
        if num < 1 or num > n_sources:
            if num not in invalid:
                invalid.append(num)
        elif num not in seen:
            seen.append(num)
    return {
        "cited_ids": [f"S{n}" for n in seen],
        "invalid_ids": [f"S{n}" for n in invalid],
    }


@dataclass
class RagAnswer:
    question: str
    answer: str
    sources: list[dict[str, Any]] = field(default_factory=list)
    cited_sources: list[str] = field(default_factory=list)
    invalid_citations: list[str] = field(default_factory=list)
    refused: bool = False
    refusal_reason: str | None = None
    pipeline_refused: bool = False
    model: str = ""
    backend: str = ""
    usage: dict[str, Any] = field(default_factory=dict)
    latency_ms: dict[str, float] = field(default_factory=dict)
    context_chars: int = 0
    retrieval_query: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "answer": self.answer,
            "sources": self.sources,
            "cited_sources": self.cited_sources,
            "invalid_citations": self.invalid_citations,
            "refused": self.refused,
            "refusal_reason": self.refusal_reason,
            "pipeline_refused": self.pipeline_refused,
            "model": self.model,
            "backend": self.backend,
            "usage": self.usage,
            "latency_ms": {k: round(float(v), 2) for k, v in self.latency_ms.items()},
            "context_chars": self.context_chars,
            "retrieval_query": self.retrieval_query,
        }


def format_context(retrieved: list[RetrievedChunk], max_chars: int) -> tuple[str, list[RetrievedChunk]]:
    """Monta os blocos [S#] respeitando o orçamento de caracteres."""
    blocks: list[str] = []
    used: list[RetrievedChunk] = []
    total = 0
    for item in retrieved:
        source = item.to_dict()
        location = f"{source['title']} — {source['source_path']}"
        if source.get("page"):
            location += f", p. {source['page']}"
        elif source.get("segment"):
            location += f", {source['segment']}"
        text = source["text"].strip()
        header = f"[{source['id']}] Fonte: {location}\n"
        remaining = max_chars - total - (2 if blocks else 0) - len(header)
        if remaining < 120:
            break
        if len(text) > remaining:
            text = text[: remaining - 1].rsplit(" ", 1)[0] + "…"
        block = f"{header}{text}"
        blocks.append(block)
        used.append(item)
        total += len(block) + (2 if len(blocks) > 1 else 0)
    return "\n\n".join(blocks), used


def _prepare_history(history: list[dict[str, str]] | None, max_messages: int) -> list[dict[str, str]]:
    if not history or max_messages <= 0:
        return []
    cleaned: list[dict[str, str]] = []
    for msg in history:
        role = msg.get("role")
        content = (msg.get("content") or "").strip()
        if role in {"user", "assistant"} and content:
            cleaned.append({"role": role, "content": content})
    cleaned = cleaned[-max_messages:]
    while cleaned and cleaned[0]["role"] != "user":
        cleaned.pop(0)
    # remove mensagens consecutivas com o mesmo papel (alguns templates exigem alternância)
    normalized: list[dict[str, str]] = []
    for msg in cleaned:
        if normalized and normalized[-1]["role"] == msg["role"]:
            normalized[-1] = msg
        else:
            normalized.append(msg)
    return normalized


def _needs_contextualization(question: str) -> bool:
    norm = normalize_for_match(question)
    if not norm:
        return False
    if _FOLLOWUP_RE.search(norm):
        return True
    topic_tokens = [
        tok for tok in norm.split() if tok not in STOPWORDS_PT and tok not in _INTERROGATIVES_PT and len(tok) > 1
    ]
    return len(topic_tokens) <= 1


def contextualize_query(
    question: str,
    history: list[dict[str, str]],
    cfg: Config,
    llm: BaseLLMClient | None = None,
) -> tuple[str, bool]:
    """Expande perguntas de acompanhamento usando o histórico antes da busca vetorial."""
    if not history or not bool(cfg.get("retrieval.contextualize_history", True)):
        return question, False
    if not _needs_contextualization(question):
        return question, False
    prev_users = [
        msg["content"].strip()
        for msg in history
        if msg.get("role") == "user" and msg.get("content", "").strip() and msg["content"].strip() != question
    ]
    if not prev_users:
        return question, False

    mode = str(cfg.get("retrieval.contextualize_mode", "heuristic")).strip().lower()
    if mode == "llm" and llm is not None and getattr(llm, "backend", "") != "mock":
        hist_lines = "\n".join(f"{m['role']}: {m['content']}" for m in history[-4:])
        messages = [
            {
                "role": "system",
                "content": (
                    "Reescreva a última pergunta do usuário como uma consulta autônoma e objetiva "
                    "para busca em documentos, resolvendo pronomes com base no histórico. "
                    "Responda apenas com a pergunta reescrita, sem responder ao conteúdo."
                ),
            },
            {"role": "user", "content": f"HISTÓRICO:\n{hist_lines}\n\nPERGUNTA ATUAL:\n{question}"},
        ]
        try:
            resp = llm.generate(messages, task="rewrite_query", temperature=0.0, max_tokens=96, timeout_s=30.0)
            rewritten = " ".join((resp.text or "").splitlines()).strip().strip('"')
            if rewritten and len(rewritten) <= 300 and not is_refusal_text(rewritten):
                return rewritten, rewritten != question
        except LLMError:
            pass

    context_prefix = " ".join(prev_users[-2:])
    if len(context_prefix) > 260:
        context_prefix = context_prefix[-260:].split(" ", 1)[-1]
    expanded = f"{context_prefix} {question}".strip()
    return expanded, expanded != question


class RagEngine:
    """Responde perguntas com contexto recuperado, histórico opcional e citações."""

    def __init__(self, cfg: Config, retriever: Retriever, llm: BaseLLMClient):
        self.cfg = cfg
        self.retriever = retriever
        self.llm = llm
        self.system_prompt = load_prompt(cfg, "prompts.system")

    def _prepare_turn(
        self,
        question: str,
        *,
        top_k: int | None = None,
        min_score: float | None = None,
        history: list[dict[str, str]] | None = None,
    ) -> dict[str, Any]:
        question = (question or "").strip()
        if not question:
            raise ValueError("A pergunta não pode estar vazia.")
        cleaned_history = _prepare_history(history, int(self.cfg.get("llm.history_messages", 6)))
        retrieval_query, was_contextualized = contextualize_query(
            question, cleaned_history, self.cfg, llm=self.llm
        )
        started = time.perf_counter()
        retrieved = self.retriever.retrieve(retrieval_query, top_k=top_k, min_score=min_score)
        t_retrieval = (time.perf_counter() - started) * 1000.0
        eff_retrieval_query = retrieval_query if was_contextualized else None

        if not retrieved:
            reason = (
                "nenhum trecho recuperado"
                if not self.retriever.index.chunks
                else "nenhum trecho atingiu a similaridade mínima (retrieval.min_score)"
            )
            early = RagAnswer(
                question=question,
                answer=NO_ANSWER_TEXT,
                refused=True,
                refusal_reason=reason,
                pipeline_refused=True,
                model=self.llm.model,
                backend=self.llm.backend,
                latency_ms={
                    "retrieval": t_retrieval,
                    "generation": 0.0,
                    "total": (time.perf_counter() - started) * 1000.0,
                },
                retrieval_query=eff_retrieval_query,
            )
            return {"early": early, "started": started, "t_retrieval": t_retrieval, "retrieval_query": eff_retrieval_query}

        max_context_chars = int(self.cfg.get("llm.max_context_chars", 6000))
        context, used = format_context(retrieved, max_context_chars)
        user_prompt = render_prompt(self.cfg, "prompts.user", context=context, question=question)
        messages: list[dict[str, str]] = [{"role": "system", "content": self.system_prompt}]
        messages.extend(cleaned_history)
        messages.append({"role": "user", "content": user_prompt})
        sources = [item.to_dict() for item in used]
        return {
            "early": None,
            "question": question,
            "messages": messages,
            "sources": sources,
            "context_chars": len(context),
            "started": started,
            "t_retrieval": t_retrieval,
            "retrieval_query": eff_retrieval_query,
        }

    def _finalize_answer(self, prep: dict[str, Any], response: Any, t_generation: float) -> RagAnswer:
        sources = prep["sources"]
        citations = parse_citations(response.text, len(sources))
        refused = is_refusal_text(response.text)
        return RagAnswer(
            question=prep["question"],
            answer=response.text,
            sources=sources,
            cited_sources=citations["cited_ids"],
            invalid_citations=citations["invalid_ids"],
            refused=refused,
            refusal_reason="resposta do modelo indicou ausência de informação" if refused else None,
            pipeline_refused=False,
            model=response.model,
            backend=response.backend,
            usage={
                "prompt_tokens": response.prompt_tokens,
                "completion_tokens": response.completion_tokens,
                "total_tokens": response.total_tokens,
            },
            latency_ms={
                "retrieval": prep["t_retrieval"],
                "generation": t_generation,
                "total": (time.perf_counter() - prep["started"]) * 1000.0,
            },
            context_chars=prep["context_chars"],
            retrieval_query=prep["retrieval_query"],
        )

    def answer(
        self,
        question: str,
        *,
        top_k: int | None = None,
        min_score: float | None = None,
        history: list[dict[str, str]] | None = None,
    ) -> RagAnswer:
        prep = self._prepare_turn(question, top_k=top_k, min_score=min_score, history=history)
        if prep["early"] is not None:
            return prep["early"]
        gen_started = time.perf_counter()
        response = self.llm.generate(
            prep["messages"],
            task="chat",
            temperature=float(self.cfg.get("llm.temperature", 0.1)),
            top_p=float(self.cfg.get("llm.top_p", 0.9)),
            max_tokens=int(self.cfg.get("llm.max_tokens", 512)),
            timeout_s=float(self.cfg.get("llm.timeout_s", 180)),
        )
        t_generation = (time.perf_counter() - gen_started) * 1000.0
        return self._finalize_answer(prep, response, t_generation)

    def answer_stream(
        self,
        question: str,
        *,
        top_k: int | None = None,
        min_score: float | None = None,
        history: list[dict[str, str]] | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Executa RAG emitindo {'type': 'sources'}, {'type': 'delta'} e {'type': 'done'}."""
        prep = self._prepare_turn(question, top_k=top_k, min_score=min_score, history=history)
        if prep["early"] is not None:
            early: RagAnswer = prep["early"]
            yield {"type": "sources", "sources": [], "retrieval_query": early.retrieval_query}
            yield {"type": "delta", "text": early.answer}
            yield {"type": "done", "answer": early}
            return

        yield {
            "type": "sources",
            "sources": prep["sources"],
            "retrieval_query": prep["retrieval_query"],
        }
        gen_started = time.perf_counter()
        final_response = None
        for event in self.llm.generate_stream(
            prep["messages"],
            task="chat",
            temperature=float(self.cfg.get("llm.temperature", 0.1)),
            top_p=float(self.cfg.get("llm.top_p", 0.9)),
            max_tokens=int(self.cfg.get("llm.max_tokens", 512)),
            timeout_s=float(self.cfg.get("llm.timeout_s", 180)),
        ):
            if event["type"] == "delta":
                yield {"type": "delta", "text": event["text"]}
            elif event["type"] == "done":
                final_response = event["response"]
        if final_response is None:  # pragma: no cover - proteção defensiva
            raise LLMError("Stream encerrado sem resposta final do LLM.")
        t_generation = (time.perf_counter() - gen_started) * 1000.0
        yield {"type": "done", "answer": self._finalize_answer(prep, final_response, t_generation)}
