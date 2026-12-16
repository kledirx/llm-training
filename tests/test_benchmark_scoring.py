"""Testes das métricas do benchmark (score_item, aggregate, juiz, tokens)."""

from __future__ import annotations

import pytest

from llm_lab.benchmark import (
    aggregate,
    parse_judge_response,
    score_item,
    strip_citation_markers,
    suggest_min_score,
    token_metrics,
)
from llm_lab.rag import RagAnswer
from llm_lab.utils import normalize_for_match


def source(sid: str, doc_id: str, chunk_id: str, score: float = 0.9) -> dict:
    return {
        "id": sid,
        "doc_id": doc_id,
        "chunk_id": chunk_id,
        "title": f"Doc {doc_id}",
        "source_path": f"data/raw/txt/{doc_id}.txt",
        "score": score,
        "text": "texto",
    }


def make_rag(
    answer: str,
    sources: list[dict] | None = None,
    *,
    refused: bool | None = None,
    pipeline_refused: bool = False,
    latency_ms: float = 100.0,
    completion_tokens: int | None = 20,
) -> RagAnswer:
    from llm_lab.llm import is_refusal_text

    sources = sources if sources is not None else [source("S1", "d1", "c1")]
    cited = [f"S{s['id'][1:]}" for s in sources if f"[{s['id']}]" in answer]
    return RagAnswer(
        question="Pergunta?",
        answer=answer,
        sources=sources,
        cited_sources=cited,
        refused=is_refusal_text(answer) if refused is None else refused,
        pipeline_refused=pipeline_refused,
        model="mock",
        backend="mock",
        usage={"prompt_tokens": 100, "completion_tokens": completion_tokens, "total_tokens": 120},
        latency_ms={"retrieval": 5.0, "generation": latency_ms, "total": latency_ms + 5.0},
        context_chars=500,
    )


ITEM = {
    "qa_id": "q1",
    "origin": "manual",
    "question": "Qual o prazo?",
    "reference_answer": "O prazo é de trinta dias corridos.",
    "source_doc_id": "d1",
    "source_chunk_id": "c1",
    "unanswerable": False,
}
UNANSWERABLE = {
    "qa_id": "q2",
    "origin": "manual",
    "question": "Tempo em Marte?",
    "reference_answer": "",
    "source_doc_id": None,
    "source_chunk_id": None,
    "unanswerable": True,
}


def test_token_metrics_basic() -> None:
    # Os marcadores [S#] viram espaço antes da normalização (espaços extras são colapsados depois).
    assert strip_citation_markers("Resposta [S1] e [S2].") == "Resposta   e  ."
    metrics = token_metrics("O prazo é trinta dias [S1].", "O prazo é de trinta dias corridos.")
    # stopwords ("o", "e", "de") são removidas; "prazo", "trinta", "dias" coincidem
    assert metrics["recall"] == pytest.approx(3 / 4)
    assert metrics["precision"] == pytest.approx(1.0)
    assert metrics["f1"] == pytest.approx(2 * (3 / 4) * 1.0 / (3 / 4 + 1.0))
    assert metrics["exact_match"] == 0.0
    assert token_metrics("igual", "igual")["exact_match"] == 1.0
    assert token_metrics("x", "de a o") == {"precision": None, "recall": None, "f1": None, "exact_match": None}


def test_unanswerable_passes_only_when_refused() -> None:
    refused = score_item(UNANSWERABLE, make_rag("Não encontrei essa informação nos documentos fornecidos.", []))
    assert refused["passed"] is True and refused["refused"] is True
    assert refused["retrieval_hit"] is None and refused["citation_hit"] is None
    assert refused["token_recall"] is None

    answered = score_item(UNANSWERABLE, make_rag("Faz sol em Marte [S1]."))
    assert answered["passed"] is False
    assert any("deveria recusar" in r for r in answered["failure_reasons"])


def test_answerable_passes_with_valid_citation_and_recall() -> None:
    row = score_item(ITEM, make_rag("O prazo é de trinta dias corridos [S1].\n\nFontes: [S1]"))
    assert row["passed"] is True, row["failure_reasons"]
    assert row["retrieval_hit"] is True and row["retrieval_rank"] == 1 and row["retrieval_mrr"] == 1.0
    assert row["citation_hit"] is True
    assert row["citations_ok"] is True
    assert row["token_recall"] == pytest.approx(1.0)
    assert row["failure_reasons"] == []


def test_answerable_failure_modes() -> None:
    # sem citação válida
    no_cite = score_item(ITEM, make_rag("O prazo é de trinta dias corridos."))
    assert no_cite["passed"] is False
    assert "sem citação válida" in no_cite["failure_reasons"]

    # cita fonte inexistente
    invalid = score_item(ITEM, make_rag("O prazo é de trinta dias corridos [S1] e [S9]."))
    assert invalid["passed"] is False
    assert invalid["invalid_citations"] == ["S9"]
    assert any("cita fonte inexistente" in r for r in invalid["failure_reasons"])

    # cita fonte válida, porém errada (não é o chunk-fonte)
    wrong_sources = [source("S1", "d2", "c2"), source("S2", "d1", "c1")]
    wrong = score_item(ITEM, make_rag("O prazo é de trinta dias corridos [S2].", wrong_sources))
    assert wrong["retrieval_hit"] is True and wrong["retrieval_rank"] == 2
    assert wrong["retrieval_mrr"] == 0.5
    assert wrong["citation_hit"] is True
    assert wrong["passed"] is True

    wrong2 = score_item(ITEM, make_rag("O prazo é de trinta dias corridos [S1].", wrong_sources))
    assert wrong2["retrieval_hit"] is True and wrong2["retrieval_rank"] == 2
    assert wrong2["citation_hit"] is False
    assert wrong2["passed"] is False
    assert "não citou a fonte correta" in wrong2["failure_reasons"]

    # chunk-fonte não recuperado
    missing = score_item(ITEM, make_rag("O prazo é de trinta dias corridos [S1].", [source("S1", "d2", "c2")]))
    assert missing["retrieval_hit"] is False
    assert any("não foi recuperado" in r for r in missing["failure_reasons"])

    # recusa indevida
    false_refusal = score_item(ITEM, make_rag("Não encontrei essa informação nos documentos fornecidos."))
    assert false_refusal["passed"] is False
    assert "recusa indevida" in false_refusal["failure_reasons"]

    # recall de tokens baixo
    low = score_item(ITEM, make_rag("Resposta completamente diferente [S1]."))
    assert low["passed"] is False
    assert any("recall de referência" in r for r in low["failure_reasons"])

    # busca só por documento (sem chunk-fonte)
    doc_only = dict(ITEM, source_chunk_id=None)
    row = score_item(doc_only, make_rag("O prazo é de trinta dias corridos [S1]."))
    assert row["passed"] is True and row["citation_hit"] is True and row["retrieval_hit"] is True


def test_judge_overrides_token_recall_thresholds() -> None:
    judge_ok = {"faithfulness": 4, "correctness": 4, "citation_quality": 3, "rationale": "ok"}
    row = score_item(ITEM, make_rag("Resposta completamente diferente [S1]."), judge_ok)
    assert row["passed"] is True and row["judge"] == judge_ok

    for bad in (
        {"faithfulness": 3, "correctness": 5, "citation_quality": 5},
        {"faithfulness": 5, "correctness": 3, "citation_quality": 5},
        {"faithfulness": 5, "correctness": 5, "citation_quality": 2},
    ):
        res = score_item(ITEM, make_rag("O prazo é de trinta dias corridos [S1]."), bad)
        assert res["passed"] is False
        assert any(r.startswith("juiz:") for r in res["failure_reasons"])

    # Erro do juiz não deve zerar as notas nem mascarar o fallback por recall
    judge_err = {"error": "tempo esgotado"}
    fallback_ok = score_item(ITEM, make_rag("O prazo é de trinta dias corridos [S1]."), judge_err)
    assert fallback_ok["passed"] is True
    assert fallback_ok["judge"] == judge_err
    fallback_fail = score_item(ITEM, make_rag("Resposta diferente [S1]."), judge_err)
    assert fallback_fail["passed"] is False
    assert any("recall de referência" in r for r in fallback_fail["failure_reasons"])


def test_parse_judge_response_validation() -> None:
    parsed = parse_judge_response('```json\n{"faithfulness": 5, "correctness": "4", "citation_quality": 3.6, "rationale": "boa"}\n```')
    assert parsed == {"faithfulness": 5, "correctness": 4, "citation_quality": 4, "rationale": "boa"}
    for bad in (
        '{"faithfulness": 0, "correctness": 3, "citation_quality": 3}',
        '{"faithfulness": 6, "correctness": 3, "citation_quality": 3}',
        '{"faithfulness": true, "correctness": 3, "citation_quality": 3}',
        '{"faithfulness": "x", "correctness": 3, "citation_quality": 3}',
        '{"faithfulness": 3, "correctness": 3}',
        "[1, 2, 3]",
        "sem json",
    ):
        with pytest.raises((ValueError, TypeError)):
            parse_judge_response(bad)


def test_aggregate_metrics_and_latency() -> None:
    rows = [
        score_item(ITEM, make_rag("O prazo é de trinta dias corridos [S1].", latency_ms=200.0, completion_tokens=40)),
        score_item(UNANSWERABLE, make_rag("Não encontrei essa informação nos documentos fornecidos.", [])),
        score_item(
            ITEM,
            make_rag(
                "Não encontrei essa informação nos documentos fornecidos.",
                latency_ms=100.0,
                completion_tokens=10,
            ),
        ),
    ]
    agg = aggregate(rows)
    assert agg["total"] == 3 and agg["passed"] == 2 and agg["pass_rate"] == pytest.approx(2 / 3, abs=1e-4)
    assert agg["answerable_total"] == 2 and agg["answerable_passed"] == 1
    assert agg["unanswerable_total"] == 1 and agg["unanswerable_passed"] == 1
    assert agg["refusal_accuracy"] == 1.0
    assert agg["false_refusal_rate"] == 0.5
    # As duas perguntas respondíveis têm fonte-ouro e ambos os trechos são recuperados,
    # inclusive na linha com recusa indevida (a recuperação acontece antes da geração).
    assert agg["retrieval_hit_rate"] == pytest.approx(1.0)
    assert agg["retrieval_mrr"] == pytest.approx(1.0)
    assert agg["citation_hit_rate"] == pytest.approx(0.5)
    assert agg["citation_valid_rate"] == pytest.approx(0.5)
    assert agg["judge_enabled"] is False
    assert agg["latency_retrieval_mean_ms"] == 5.0
    assert agg["latency_total_p95_ms"] is not None
    assert agg["tokens_per_second_mean"] is not None and agg["tokens_per_second_mean"] > 0
    assert normalize_for_match("Não encontrei") == "nao encontrei"


def test_suggest_min_score_separable_overlapping_and_without_unanswerable() -> None:
    ans_high = score_item(
        ITEM,
        make_rag("O prazo é de trinta dias corridos [S1].", [source("S1", "d1", "c1", score=0.84)]),
    )
    ans_mid = score_item(
        ITEM,
        make_rag("O prazo é de trinta dias corridos [S1].", [source("S1", "d1", "c1", score=0.78)]),
    )
    unans_low = score_item(
        UNANSWERABLE,
        make_rag("Não encontrei essa informação nos documentos fornecidos.", [source("S1", "d2", "c2", score=0.62)]),
    )
    # Sem perguntas unanswerable, retorna estatísticas sem recomendar corte
    only_ans = suggest_min_score([ans_high, ans_mid])
    assert only_ans is not None and only_ans["recommended_min_score"] is None
    assert only_ans["answerable_min"] == pytest.approx(0.78)

    # Separável: ponto ótimo fica entre 0.62 e 0.78
    cal = suggest_min_score([ans_high, ans_mid, unans_low])
    assert cal is not None
    assert cal["separable"] is True
    assert 0.62 < cal["recommended_min_score"] < 0.78
    assert cal["expected_answerable_kept"] == 1.0
    assert cal["expected_unanswerable_blocked"] == 1.0

    # Em modo híbrido, usa dense_score quando presente
    hybrid_ans = dict(ans_mid, retrieved=[{"id": "S1", "score": 0.45, "dense_score": 0.81}])
    hybrid_unans = dict(unans_low, retrieved=[{"id": "S1", "score": 0.50, "dense_score": 0.65}])
    cal_hybrid = suggest_min_score([hybrid_ans, hybrid_unans])
    assert cal_hybrid is not None
    assert cal_hybrid["separable"] is True
    assert 0.65 < cal_hybrid["recommended_min_score"] < 0.81
