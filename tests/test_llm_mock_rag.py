"""Testes do cliente mock, prompts, recusa e RagEngine (sem rede)."""

from __future__ import annotations

from typing import Any

import pytest

from llm_lab.benchmark import parse_judge_response
from llm_lab.constants import NO_ANSWER_TEXT
from llm_lab.llm import LLMError, MockLLMClient, is_refusal_text, make_llm_client
from llm_lab.prompts import PromptError, load_prompt, render_prompt
from llm_lab.qa import normalize_generated_items, parse_json_payload
from llm_lab.rag import RagAnswer, RagEngine, contextualize_query, format_context
from llm_lab.vector_store import RetrievedChunk


def test_is_refusal_text_detects_abstention_variants() -> None:
    assert is_refusal_text(NO_ANSWER_TEXT)
    assert is_refusal_text("Não encontrei a informação nos documentos fornecidos.")
    assert is_refusal_text("Essa informação não consta nos documentos.")
    assert not is_refusal_text("O prazo é de trinta dias corridos [S1].")


def test_prompts_load_and_render(cfg) -> None:
    system = load_prompt(cfg, "prompts.system")
    assert "CONTEXTO" in system and "[S1]" in system
    rendered = render_prompt(cfg, "prompts.user", context="[S1] Fonte: X\nTexto", question="Qual?")
    assert "Qual?" in rendered and "[S1] Fonte: X" in rendered
    with pytest.raises(PromptError):
        render_prompt(cfg, "prompts.nao_existe")


def test_mock_chat_extracts_sentence_with_citation(cfg) -> None:
    llm = MockLLMClient()
    prompt = render_prompt(
        cfg,
        "prompts.user",
        context=(
            "[S1] Fonte: Política de Férias — data/raw/txt/ferias.txt\n"
            "A política de férias garante trinta dias corridos de descanso remunerado por ano."
        ),
        question="Quantos dias de férias a política garante?",
    )
    response = llm.generate([{"role": "user", "content": prompt}], task="chat")
    assert "trinta dias" in response.text
    assert "[S1]" in response.text
    assert not is_refusal_text(response.text)

    unrelated = render_prompt(
        cfg,
        "prompts.user",
        context="[S1] Fonte: X\nO estacionamento possui vagas no segundo andar.",
        question="Qual é a previsão do tempo em Marte para amanhã?",
    )
    refused = llm.generate([{"role": "user", "content": unrelated}], task="chat")
    assert refused.text == NO_ANSWER_TEXT

    no_context = llm.generate([{"role": "user", "content": "Pergunta sem contexto"}], task="chat")
    assert no_context.text == NO_ANSWER_TEXT


def test_mock_generate_questions_produces_parseable_json(cfg) -> None:
    llm = MockLLMClient()
    chunk = (
        "A política de férias garante trinta dias corridos de descanso remunerado por ano. "
        "As férias devem ser solicitadas com trinta dias de antecedência ao gestor imediato. "
        "É permitido vender até dez dias de férias com concordância formal."
    )
    prompt = render_prompt(
        cfg, "prompts.generate_qa", n_questions=2, language="português do Brasil", chunk_text=chunk
    )
    response = llm.generate([{"role": "user", "content": prompt}], task="generate_questions")
    payload = parse_json_payload(response.text)
    items = normalize_generated_items(payload, 2)
    assert len(items) == 2
    assert all(item["question"].endswith("?") for item in items)
    assert all(item["answer"] in chunk for item in items)


def test_parse_json_payload_accepts_fences_and_trailing_text() -> None:
    assert parse_json_payload('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json_payload('Resposta: {"items": [{"question": "q?", "answer": "a"}]} fim') == {
        "items": [{"question": "q?", "answer": "a"}]
    }
    with pytest.raises(ValueError):
        parse_json_payload("sem json aqui")
    assert normalize_generated_items({"questions": [{"pergunta": "Pergunta válida?", "resposta": "Sim"}]}, 5) == [
        {"question": "Pergunta válida?", "answer": "Sim"}
    ]
    assert normalize_generated_items({"items": [{"question": "curta", "answer": "x"}]}, 5) == []


def test_mock_judge_respects_unanswerable_and_refusal(cfg) -> None:
    llm = MockLLMClient()

    def judge(question: str, context: str, reference: str, answer: str, unanswerable: bool) -> dict[str, Any]:
        prompt = render_prompt(
            cfg,
            "prompts.judge",
            question=question,
            context=context,
            reference=reference,
            answer=answer,
            unanswerable_note=(
                "ATENÇÃO: ESTA PERGUNTA NÃO POSSUI RESPOSTA NO CORPUS."
                if unanswerable
                else "A pergunta POSSUI resposta no corpus."
            ),
        )
        response = llm.generate([{"role": "user", "content": prompt}], task="judge")
        return parse_judge_response(response.text)

    good = judge(
        "Quantos dias de férias?",
        "[S1] Fonte: X\nA política garante trinta dias corridos de descanso.",
        "A política garante trinta dias corridos de descanso.",
        "A política garante trinta dias corridos de descanso [S1].",
        False,
    )
    assert good["correctness"] == 5 and good["faithfulness"] == 5 and good["citation_quality"] == 5

    refused = judge("Quantos dias de férias?", "[S1] Fonte: X\ntexto", "trinta dias", NO_ANSWER_TEXT, False)
    assert refused["correctness"] == 1

    unanswerable_ok = judge("Tempo em Marte?", "[S1] Fonte: X\ntexto", "contexto", NO_ANSWER_TEXT, True)
    assert unanswerable_ok["correctness"] == 5 and unanswerable_ok["citation_quality"] == 5

    unanswerable_bad = judge("Tempo em Marte?", "[S1] Fonte: X\ntexto", "contexto", "Faz sol [S1].", True)
    assert unanswerable_bad["correctness"] == 1


def test_make_llm_client_rejects_unknown_backend(cfg) -> None:
    cfg.data["llm"]["backend"] = "desconhecido"
    with pytest.raises(LLMError, match="inválido"):
        make_llm_client(cfg)


def test_format_context_respects_budget_and_adds_delimiters() -> None:
    items = [
        RetrievedChunk(
            chunk={"chunk_id": "c1", "doc_id": "d1", "title": "Doc 1", "source_path": "a.txt", "text": "x" * 300, "segment": "página 1"},
            score=0.9,
            rank=0,
        ),
        RetrievedChunk(
            chunk={"chunk_id": "c2", "doc_id": "d2", "title": "Doc 2", "source_path": "b.txt", "text": "y" * 300, "page": 2},
            score=0.8,
            rank=1,
        ),
    ]
    context, used = format_context(items, max_chars=260)
    assert len(used) == 1
    assert context.startswith("[S1] Fonte: Doc 1 — a.txt, página 1")
    assert context.endswith("…")
    full, used_all = format_context(items, max_chars=5000)
    assert len(used_all) == 2 and "\n\n[S2] Fonte: Doc 2 — b.txt, p. 2\n" in full


class _StubRetriever:
    def __init__(self, items: list[RetrievedChunk], meta: dict[str, Any] | None = None):
        self.items = items
        self.meta = meta or {}
        self.index = type("Idx", (), {"chunks": items if items else [1]})()
        self.calls: list[dict[str, Any]] = []

    def retrieve(self, query: str, top_k: int | None = None, min_score: float | None = None):
        self.calls.append({"query": query, "top_k": top_k, "min_score": min_score})
        return self.items


class _RecordingLLM:
    backend = "stub"
    model = "stub-model"

    def __init__(self, text: str):
        self.text = text
        self.calls: list[dict[str, Any]] = []

    def generate(self, messages, **kwargs):
        from llm_lab.llm import LLMResponse

        self.calls.append({"messages": messages, **kwargs})
        return LLMResponse(text=self.text, model=self.model, backend=self.backend, latency_ms=1.0)


def test_rag_engine_refuses_before_llm_when_nothing_retrieved(cfg) -> None:
    llm = _RecordingLLM("não deveria ser chamado")
    engine = RagEngine(cfg, _StubRetriever([]), llm)
    answer = engine.answer("Qualquer pergunta?")
    assert answer.answer == NO_ANSWER_TEXT
    assert answer.refused and answer.pipeline_refused
    assert llm.calls == []
    assert answer.sources == []


def test_rag_engine_builds_prompt_with_history_and_citations(cfg) -> None:
    items = [
        RetrievedChunk(
            chunk={
                "chunk_id": "c1",
                "doc_id": "d1",
                "title": "Política de Férias",
                "source_path": "data/raw/txt/ferias.txt",
                "source_type": "txt",
                "text": "A política de férias garante trinta dias de descanso.",
                "segment": "texto completo",
                "chars": 52,
            },
            score=0.91,
            rank=0,
        )
    ]
    llm = _RecordingLLM("A política garante trinta dias de descanso [S1].\n\nFontes: [S1]")
    retriever = _StubRetriever(items)
    engine = RagEngine(cfg, retriever, llm)
    history = [
        {"role": "user", "content": "Pergunta antiga 1"},
        {"role": "assistant", "content": "Resposta antiga 1"},
        {"role": "user", "content": "Pergunta antiga 2"},
        {"role": "assistant", "content": "Resposta antiga 2"},
        {"role": "user", "content": "Pergunta antiga 3"},
        {"role": "assistant", "content": "Resposta antiga 3"},
        {"role": "user", "content": "Pergunta antiga 4"},
    ]
    answer = engine.answer("Quantos dias de férias?", history=history)
    assert retriever.calls[0]["query"] == "Quantos dias de férias?"
    assert answer.cited_sources == ["S1"]
    assert answer.invalid_citations == []
    assert answer.refused is False
    assert answer.sources and answer.sources[0]["chunk_id"] == "c1"
    assert answer.latency_ms["total"] >= 0
    sent = llm.calls[0]["messages"]
    assert sent[0]["role"] == "system"
    assert sent[-1]["role"] == "user" and "CONTEXTO" in sent[-1]["content"]
    # histórico limitado a llm.history_messages (6) e alternando papéis
    history_sent = sent[1:-1]
    assert len(history_sent) <= int(cfg.get("llm.history_messages"))
    assert all(a["role"] != b["role"] for a, b in zip(history_sent, history_sent[1:]))
    assert history_sent and history_sent[0]["role"] == "user"
    # flag inválida em citação
    llm2 = _RecordingLLM("Resposta [S1] [S7].")
    answer2 = RagEngine(cfg, retriever, llm2).answer("Pergunta?")
    assert answer2.invalid_citations == ["S7"]
    assert isinstance(answer2, RagAnswer)
    with pytest.raises(ValueError):
        engine.answer("   ")


def test_contextualize_query_expands_followups_and_preserves_standalone(cfg) -> None:
    history = [
        {"role": "user", "content": "Como funciona a política de férias?"},
        {"role": "assistant", "content": "Garante 30 dias por ano [S1]."},
    ]
    # Pergunta autônoma não é alterada
    q_self, changed_self = contextualize_query("Qual o limite diário de reembolso?", history, cfg)
    assert q_self == "Qual o limite diário de reembolso?"
    assert changed_self is False

    # Pergunta de acompanhamento com pronome/curta é expandida
    q_follow, changed_follow = contextualize_query("E qual o prazo disso?", history, cfg)
    assert changed_follow is True
    assert "férias" in q_follow and "prazo" in q_follow

    # No RagEngine, a busca usa a query contextualizada mantendo a pergunta original no RagAnswer
    items = [
        RetrievedChunk(
            chunk={
                "chunk_id": "c1",
                "doc_id": "d1",
                "title": "Política de Férias",
                "source_path": "data/raw/txt/ferias.txt",
                "source_type": "txt",
                "text": "As férias devem ser solicitadas com trinta dias de antecedência.",
                "segment": "texto completo",
                "chars": 63,
            },
            score=0.9,
            rank=0,
        )
    ]
    retriever = _StubRetriever(items)
    llm = _RecordingLLM("Trinta dias de antecedência [S1].\n\nFontes: [S1]")
    engine = RagEngine(cfg, retriever, llm)
    ans = engine.answer("Qual o prazo?", history=history)
    assert ans.question == "Qual o prazo?"
    assert ans.retrieval_query is not None and "férias" in ans.retrieval_query
    assert retriever.calls[0]["query"] == ans.retrieval_query

    # Modo llm com fallback automático para heurística se falhar
    cfg.data["retrieval"]["contextualize_mode"] = "llm"

    class _FailingRewriteLLM(_RecordingLLM):
        backend = "openai_compatible"

        def generate(self, messages, **kwargs):
            if kwargs.get("task") == "rewrite_query":
                raise LLMError("offline")
            return super().generate(messages, **kwargs)

    ans_fallback = RagEngine(cfg, retriever, _FailingRewriteLLM("Trinta dias [S1].")).answer(
        "E quanto tempo antes?", history=history
    )
    assert ans_fallback.retrieval_query is not None and "férias" in ans_fallback.retrieval_query


def test_streaming_mock_rag_and_openai_compatible_sse(cfg, monkeypatch) -> None:
    import json as json_mod
    from llm_lab import llm as llm_mod
    from llm_lab.llm import OpenAICompatibleClient

    # 1) MockLLMClient.generate_stream + RagEngine.answer_stream
    items = [
        RetrievedChunk(
            chunk={
                "chunk_id": "c1",
                "doc_id": "d1",
                "title": "Política de Férias",
                "source_path": "data/raw/txt/ferias.txt",
                "source_type": "txt",
                "text": "A política de férias garante trinta dias corridos de descanso remunerado por ano.",
                "segment": "texto completo",
                "chars": 81,
            },
            score=0.92,
            rank=0,
        )
    ]
    engine = RagEngine(cfg, _StubRetriever(items), MockLLMClient())
    events = list(engine.answer_stream("Quantos dias de férias a política garante?"))
    assert events[0]["type"] == "sources" and len(events[0]["sources"]) == 1
    deltas = [ev["text"] for ev in events if ev["type"] == "delta"]
    assert len(deltas) >= 2
    assert events[-1]["type"] == "done"
    final_ans = events[-1]["answer"]
    assert "".join(deltas).strip() == final_ans.answer.strip()
    assert final_ans.cited_sources == ["S1"]

    # Recusa precoce em stream quando nada é recuperado
    empty_events = list(RagEngine(cfg, _StubRetriever([]), MockLLMClient()).answer_stream("Qualquer?"))
    assert [ev["type"] for ev in empty_events] == ["sources", "delta", "done"]
    assert empty_events[-1]["answer"].pipeline_refused is True

    # 2) OpenAICompatibleClient.generate_stream parseando SSE estilo llama-server
    class _FakeStreamResp:
        status_code = 200
        closed = False

        def iter_lines(self, decode_unicode=True):
            lines = [
                "data: " + json_mod.dumps({"model": "qwen-local", "choices": [{"delta": {"content": "Trinta "}, "finish_reason": None}]}),
                "",
                "data: " + json_mod.dumps({"model": "qwen-local", "choices": [{"delta": {"content": "dias [S1]."}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 20, "completion_tokens": 4, "total_tokens": 24}}),
                "data: [DONE]",
            ]
            return iter(lines)

        def close(self):
            self.closed = True

    fake_resp = _FakeStreamResp()
    monkeypatch.setattr(llm_mod.requests, "post", lambda *a, **kw: fake_resp)
    client = OpenAICompatibleClient(cfg)
    streamed = list(client.generate_stream([{"role": "user", "content": "oi"}]))
    assert fake_resp.closed is True
    assert [e["text"] for e in streamed if e["type"] == "delta"] == ["Trinta ", "dias [S1]."]
    done_resp = streamed[-1]["response"]
    assert done_resp.text == "Trinta dias [S1]."
    assert done_resp.model == "qwen-local"
    assert done_resp.total_tokens == 24
