"""Benchmark local: recuperação, citações, recusa, fidelidade/correção e desempenho."""

from __future__ import annotations

import math
import re
import statistics
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable

from .config import Config
from .constants import STOPWORDS_PT
from .llm import BaseLLMClient, LLMError
from .prompts import render_prompt
from .qa import load_generated_pairs, load_manual_qa, parse_json_payload
from .rag import RagAnswer, RagEngine, parse_citations
from .utils import (
    normalize_for_match,
    now_iso,
    read_json,
    strip_accents,
    timestamp_slug,
    write_json,
)


class BenchmarkError(RuntimeError):
    """Sem dados de avaliação ou configuração inválida para o benchmark."""


# ---------------------------------------------------------------------------
# Métricas determinísticas
# ---------------------------------------------------------------------------
def strip_citation_markers(text: str) -> str:
    return re.sub(r"\[S\d+\]", " ", text or "")


def metric_tokens(text: str) -> list[str]:
    """Tokens normalizados (sem acento, minúsculos, sem pontuação/stopwords)."""
    clean = normalize_for_match(strip_citation_markers(text))
    return [t for t in clean.split() if t and t not in STOPWORDS_PT]


def token_metrics(prediction: str, reference: str) -> dict[str, float | None]:
    ref_tokens = metric_tokens(reference)
    pred_tokens = metric_tokens(prediction)
    if not ref_tokens:
        return {"precision": None, "recall": None, "f1": None, "exact_match": None}
    common = Counter(pred_tokens) & Counter(ref_tokens)
    overlap = sum(common.values())
    precision = overlap / len(pred_tokens) if pred_tokens else 0.0
    recall = overlap / len(ref_tokens)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "exact_match": 1.0 if pred_tokens == ref_tokens else 0.0,
    }


def parse_judge_response(text: str) -> dict[str, Any]:
    """Valida o JSON do juiz: notas inteiras de 1 a 5 e justificativa curta."""
    payload = parse_json_payload(text)
    if not isinstance(payload, dict):
        raise ValueError("juiz não retornou um objeto JSON")
    result: dict[str, Any] = {}
    for key in ("faithfulness", "correctness", "citation_quality"):
        raw = payload.get(key)
        if isinstance(raw, bool) or raw is None:
            raise ValueError(f"juiz sem nota válida para '{key}'")
        if isinstance(raw, str):
            match = re.search(r"[1-5]", raw)
            if not match:
                raise ValueError(f"nota inválida para '{key}': {raw!r}")
            value = int(match.group(0))
        elif isinstance(raw, (int, float)):
            value = int(round(float(raw)))
        else:
            raise ValueError(f"nota inválida para '{key}': {raw!r}")
        if not 1 <= value <= 5:
            raise ValueError(f"nota fora de 1..5 para '{key}': {value}")
        result[key] = value
    rationale = str(payload.get("rationale") or "").strip()
    result["rationale"] = rationale[:500]
    return result


def score_item(
    item: dict[str, Any],
    rag: RagAnswer,
    judge_scores: dict[str, Any] | None = None,
    *,
    min_token_recall: float = 0.5,
) -> dict[str, Any]:
    """Calcula todas as métricas de um item e decide se ele 'passou' no benchmark."""
    unanswerable = bool(item.get("unanswerable", False))
    reference = str(item.get("reference_answer") or "")
    gold_doc = item.get("source_doc_id") or None
    gold_chunk = item.get("source_chunk_id") or None
    gold_known = bool(gold_doc or gold_chunk) and not unanswerable
    sources = rag.sources or []
    valid_cited = set(parse_citations(rag.answer, len(sources))["cited_ids"])
    invalid_cited = list(parse_citations(rag.answer, len(sources))["invalid_ids"])
    cited_sources = [s for s in sources if s.get("id") in valid_cited]

    retrieval_hit: bool | None = None
    retrieval_rank: int | None = None
    if gold_known:
        retrieval_hit = False
        for idx, source in enumerate(sources, start=1):
            matches = (
                source.get("chunk_id") == gold_chunk
                if gold_chunk
                else source.get("doc_id") == gold_doc
            )
            if matches:
                retrieval_hit = True
                retrieval_rank = idx
                break

    citation_hit: bool | None = None
    if gold_known:
        if gold_chunk:
            citation_hit = any(s.get("chunk_id") == gold_chunk for s in cited_sources)
        else:
            citation_hit = any(s.get("doc_id") == gold_doc for s in cited_sources)

    citations_ok = bool(valid_cited) and not invalid_cited
    token_scores = (
        {"precision": None, "recall": None, "f1": None, "exact_match": None}
        if unanswerable
        else token_metrics(rag.answer, reference)
    )

    reasons: list[str] = []
    if unanswerable:
        passed = bool(rag.refused)
        if not passed:
            reasons.append("deveria recusar (pergunta sem resposta no corpus), mas respondeu")
    else:
        if rag.refused:
            reasons.append("recusa indevida")
        if not valid_cited:
            reasons.append("sem citação válida")
        if invalid_cited:
            reasons.append(f"cita fonte inexistente: {', '.join(invalid_cited)}")
        if gold_known:
            if not retrieval_hit:
                reasons.append("trecho-fonte não foi recuperado no top-k")
            if not citation_hit:
                reasons.append("não citou a fonte correta")
        if judge_scores is not None and "error" not in judge_scores:
            if int(judge_scores.get("correctness", 0)) < 4:
                reasons.append("juiz: correctness < 4")
            if int(judge_scores.get("faithfulness", 0)) < 4:
                reasons.append("juiz: faithfulness < 4")
            if int(judge_scores.get("citation_quality", 0)) < 3:
                reasons.append("juiz: citation_quality < 3")
        else:
            recall = token_scores.get("recall")
            if recall is not None and float(recall) < min_token_recall:
                reasons.append(f"recall de referência abaixo de {min_token_recall:.2f} ({recall:.2f})")
        passed = not reasons

    return {
        "qa_id": item.get("qa_id"),
        "origin": item.get("origin"),
        "question": item.get("question"),
        "unanswerable": unanswerable,
        "reference_answer": reference,
        "gold_source_doc_id": gold_doc,
        "gold_source_chunk_id": gold_chunk,
        "answer": rag.answer,
        "refused": bool(rag.refused),
        "pipeline_refused": bool(rag.pipeline_refused),
        "passed": bool(passed),
        "failure_reasons": reasons,
        "retrieval_hit": retrieval_hit,
        "retrieval_rank": retrieval_rank,
        "retrieval_mrr": (1.0 / retrieval_rank) if retrieval_rank else (0.0 if retrieval_hit is not None else None),
        "citation_hit": citation_hit,
        "citations_ok": citations_ok if not unanswerable else None,
        "invalid_citations": invalid_cited,
        "cited_sources": sorted(valid_cited, key=lambda x: int(x[1:])),
        "token_precision": token_scores["precision"],
        "token_recall": token_scores["recall"],
        "token_f1": token_scores["f1"],
        "exact_match": token_scores["exact_match"],
        "judge": judge_scores,
        "retrieved": [
            {
                "id": s.get("id"),
                "doc_id": s.get("doc_id"),
                "chunk_id": s.get("chunk_id"),
                "title": s.get("title"),
                "source_path": s.get("source_path"),
                "score": s.get("score"),
                **({"dense_score": s["dense_score"]} if s.get("dense_score") is not None else {}),
            }
            for s in sources
        ],
        "context_chars": rag.context_chars,
        "latency_ms": dict(rag.latency_ms),
        "completion_tokens": (rag.usage or {}).get("completion_tokens"),
        "prompt_tokens": (rag.usage or {}).get("prompt_tokens"),
        "model": rag.model,
        "backend": rag.backend,
    }


# ---------------------------------------------------------------------------
# Conjunto de avaliação e execução
# ---------------------------------------------------------------------------
def _question_key(text: str) -> str:
    return normalize_for_match(text)


def build_eval_items(cfg: Config) -> tuple[list[dict[str, Any]], list[str]]:
    """Junta QA manual (prioritária) + pares silver do split de teste, sem duplicatas."""
    manual, warnings = load_manual_qa(cfg)
    silver: list[dict[str, Any]] = []
    for pair in load_generated_pairs(cfg, "test"):
        if pair.get("unanswerable"):
            continue
        question = str(pair.get("question") or "").strip()
        answer = str(pair.get("answer") or "").strip()
        if len(question) < 5 or not answer:
            continue
        silver.append(
            {
                "qa_id": pair.get("qa_id") or "silver-test",
                "question": question,
                "reference_answer": answer,
                "source_doc_id": pair.get("source_doc_id"),
                "source_chunk_id": pair.get("source_chunk_id"),
                "unanswerable": False,
                "origin": "silver",
                "split": "test",
            }
        )
    items: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in manual + silver:
        key = _question_key(str(item["question"]))
        if key in seen:
            continue
        seen.add(key)
        items.append(item)
    if not items:
        raise BenchmarkError(
            "Nenhum item de avaliação disponível.\n"
            "Gere dados silver (llm-lab generate-qa) ou crie data/eval/manual_qa.jsonl "
            "(veja data/eval/manual_qa.example.jsonl e docs/07-benchmark.md)."
        )
    return items, warnings


def _judge_context(rag: RagAnswer) -> str:
    if not rag.sources:
        return "(nenhum trecho recuperado)"
    blocks = []
    for source in rag.sources:
        blocks.append(f"[{source['id']}] Fonte: {source['title']} — {source['source_path']}\n{source['text']}")
    return "\n\n".join(blocks)


def run_judge(cfg: Config, llm: BaseLLMClient, item: dict[str, Any], rag: RagAnswer) -> dict[str, Any]:
    """Chama o LLM local como juiz; retorna notas ou erro (não interrompe o benchmark)."""
    unanswerable = bool(item.get("unanswerable", False))
    prompt = render_prompt(
        cfg,
        "prompts.judge",
        question=item["question"],
        context=_judge_context(rag),
        reference=item.get("reference_answer") or "(sem resposta de referência — pergunta sem resposta no corpus)",
        answer=rag.answer,
        unanswerable_note=(
            "ATENÇÃO: ESTA PERGUNTA NÃO POSSUI RESPOSTA NO CORPUS. A resposta correta é recusar."
            if unanswerable
            else "A pergunta POSSUI resposta no corpus."
        ),
    )
    messages = [
        {"role": "system", "content": "Você é um juiz rigoroso e responde somente com JSON válido."},
        {"role": "user", "content": prompt},
    ]
    try:
        response = llm.generate(
            messages,
            task="judge",
            temperature=float(cfg.get("benchmark.judge_temperature", 0.0)),
            max_tokens=int(cfg.get("benchmark.judge_max_tokens", 220)),
        )
        scores = parse_judge_response(response.text)
        scores["model"] = response.model
        return scores
    except (LLMError, ValueError, TypeError) as exc:
        return {"error": str(exc)}


def _mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


def _p95(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    idx = max(0, math.ceil(0.95 * len(ordered)) - 1)
    return round(float(ordered[idx]), 2)


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    answerable = [r for r in rows if not r["unanswerable"]]
    unanswerable = [r for r in rows if r["unanswerable"]]

    def nums(rows_: list[dict[str, Any]], key: str) -> list[float]:
        return [float(r[key]) for r in rows_ if r.get(key) is not None]

    retrieval_rows = [r for r in answerable if r.get("retrieval_hit") is not None]
    citation_rows = [r for r in answerable if r.get("citation_hit") is not None]
    judged = [r for r in answerable + unanswerable if isinstance(r.get("judge"), dict) and "error" not in r["judge"]]
    judge_errors = [r for r in rows if isinstance(r.get("judge"), dict) and "error" in r["judge"]]
    gen_latencies = [float((r.get("latency_ms") or {}).get("generation", 0.0)) for r in rows]
    ret_latencies = [float((r.get("latency_ms") or {}).get("retrieval", 0.0)) for r in rows]
    tot_latencies = [float((r.get("latency_ms") or {}).get("total", 0.0)) for r in rows]
    tps: list[float] = []
    for r in rows:
        ct = r.get("completion_tokens")
        ms = float((r.get("latency_ms") or {}).get("generation", 0.0))
        if ct and ms > 0:
            tps.append(float(ct) / (ms / 1000.0))

    total = len(rows)
    passed = sum(1 for r in rows if r["passed"])
    return {
        "total": total,
        "passed": passed,
        "pass_rate": round(passed / total, 4) if total else None,
        "answerable_total": len(answerable),
        "answerable_passed": sum(1 for r in answerable if r["passed"]),
        "answerable_pass_rate": (
            round(sum(1 for r in answerable if r["passed"]) / len(answerable), 4) if answerable else None
        ),
        "unanswerable_total": len(unanswerable),
        "unanswerable_passed": sum(1 for r in unanswerable if r["passed"]),
        "unanswerable_pass_rate": (
            round(sum(1 for r in unanswerable if r["passed"]) / len(unanswerable), 4) if unanswerable else None
        ),
        "refusal_accuracy": (
            round(sum(1 for r in unanswerable if r["passed"]) / len(unanswerable), 4) if unanswerable else None
        ),
        "false_refusal_rate": (
            round(sum(1 for r in answerable if r["refused"]) / len(answerable), 4) if answerable else None
        ),
        "retrieval_evaluated": len(retrieval_rows),
        "retrieval_hit_rate": _mean([1.0 if r["retrieval_hit"] else 0.0 for r in retrieval_rows]),
        "retrieval_mrr": _mean([float(r["retrieval_mrr"]) for r in retrieval_rows if r.get("retrieval_mrr") is not None]),
        "citation_evaluated": len(citation_rows),
        "citation_hit_rate": _mean([1.0 if r["citation_hit"] else 0.0 for r in citation_rows]),
        "citation_valid_rate": _mean([1.0 if r.get("citations_ok") else 0.0 for r in answerable]),
        "invalid_citation_rate": _mean([1.0 if r.get("invalid_citations") else 0.0 for r in answerable]),
        "token_precision_mean": _mean(nums(answerable, "token_precision")),
        "token_recall_mean": _mean(nums(answerable, "token_recall")),
        "token_f1_mean": _mean(nums(answerable, "token_f1")),
        "exact_match_rate": _mean(nums(answerable, "exact_match")),
        "judge_enabled": bool(judged or judge_errors),
        "judge_evaluated": len(judged),
        "judge_errors": len(judge_errors),
        "judge_faithfulness_mean": _mean([float(r["judge"]["faithfulness"]) for r in judged]),
        "judge_correctness_mean": _mean([float(r["judge"]["correctness"]) for r in judged]),
        "judge_citation_quality_mean": _mean([float(r["judge"]["citation_quality"]) for r in judged]),
        "latency_retrieval_mean_ms": _mean(ret_latencies),
        "latency_retrieval_p95_ms": _p95(ret_latencies),
        "latency_generation_mean_ms": _mean(gen_latencies),
        "latency_generation_p95_ms": _p95(gen_latencies),
        "latency_total_mean_ms": _mean(tot_latencies),
        "latency_total_p95_ms": _p95(tot_latencies),
        "tokens_per_second_mean": _mean(tps),
        "context_chars_mean": _mean([float(r.get("context_chars") or 0.0) for r in rows]),
    }


def _row_max_dense_score(row: dict[str, Any]) -> float | None:
    retrieved = row.get("retrieved") or []
    scores: list[float] = []
    for item in retrieved:
        raw = item.get("dense_score")
        if raw is None:
            raw = item.get("score")
        if isinstance(raw, (int, float)):
            scores.append(float(raw))
    return max(scores) if scores else None


def suggest_min_score(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Analisa os scores de cosseno para sugerir um corte retrieval.min_score."""
    answerable_scores = [
        score
        for r in rows
        if not r.get("unanswerable") and (score := _row_max_dense_score(r)) is not None
    ]
    unanswerable_scores = [
        score
        for r in rows
        if r.get("unanswerable") and (score := _row_max_dense_score(r)) is not None
    ]
    if not answerable_scores:
        return None
    ans_min = round(min(answerable_scores), 4)
    ans_med = round(float(statistics.median(answerable_scores)), 4)
    if not unanswerable_scores:
        return {
            "recommended_min_score": None,
            "answerable_count": len(answerable_scores),
            "unanswerable_count": 0,
            "answerable_min": ans_min,
            "answerable_median": ans_med,
            "unanswerable_max": None,
            "note": (
                "Adicione perguntas sem resposta (unanswerable=true) em data/eval/manual_qa.jsonl "
                "para calibrar retrieval.min_score."
            ),
        }

    unique_scores = sorted(set(answerable_scores + unanswerable_scores))
    candidates: list[float] = [max(0.0, unique_scores[0] - 0.01)]
    for a, b in zip(unique_scores, unique_scores[1:]):
        candidates.append((a + b) / 2.0)
    candidates.append(min(0.99, unique_scores[-1] + 0.01))

    best_key: tuple[float, float, float, float] | None = None
    best_t = 0.0
    best_ans_kept = 0
    best_unans_blocked = 0
    for cand in candidates:
        t = max(0.0, min(0.99, float(cand)))
        ans_kept = sum(1 for s in answerable_scores if s >= t)
        unans_blocked = sum(1 for s in unanswerable_scores if s < t)
        bal_acc = 0.5 * (ans_kept / len(answerable_scores) + unans_blocked / len(unanswerable_scores))
        ans_rate = ans_kept / len(answerable_scores)
        margin = min(abs(s - t) for s in unique_scores)
        key = (round(bal_acc, 8), round(ans_rate, 8), round(margin, 8), -t)
        if best_key is None or key > best_key:
            best_key = key
            best_t = t
            best_ans_kept = ans_kept
            best_unans_blocked = unans_blocked

    return {
        "recommended_min_score": round(best_t, 4),
        "answerable_count": len(answerable_scores),
        "unanswerable_count": len(unanswerable_scores),
        "answerable_min": ans_min,
        "answerable_median": ans_med,
        "unanswerable_max": round(max(unanswerable_scores), 4),
        "expected_answerable_kept": round(best_ans_kept / len(answerable_scores), 4),
        "expected_unanswerable_blocked": round(best_unans_blocked / len(unanswerable_scores), 4),
        "separable": min(answerable_scores) > max(unanswerable_scores),
    }


def _compare(current: dict[str, Any], previous_metrics: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    skip = {"total", "answerable_total", "answerable_passed", "unanswerable_total", "unanswerable_passed",
            "passed", "judge_enabled", "judge_evaluated", "judge_errors", "retrieval_evaluated", "citation_evaluated"}
    for key, new in current.items():
        if key in skip or not isinstance(new, (int, float)):
            continue
        old = previous_metrics.get(key)
        if not isinstance(old, (int, float)):
            continue
        rows.append({"metric": key, "baseline": old, "current": new, "delta": round(float(new) - float(old), 4)})
    return rows


def run_benchmark(
    cfg: Config,
    retriever: Any,
    llm: BaseLLMClient,
    tag: str,
    *,
    compare_tag: str | None = None,
    judge: bool | None = None,
    top_k: int | None = None,
    limit: int | None = None,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Executa o benchmark completo e grava relatórios JSON + Markdown."""
    if not tag or not re.match(r"^[A-Za-z0-9._-]+$", tag):
        raise BenchmarkError("tag inválida: use apenas letras, números, ponto, hífen e sublinhado.")
    use_judge = bool(cfg.get("benchmark.judge", False)) if judge is None else bool(judge)
    top_k_eff = int(cfg.get("benchmark.top_k", cfg.get("retrieval.top_k", 5)) if top_k is None else top_k)
    items, warnings = build_eval_items(cfg)
    if limit is not None:
        items = items[: max(0, int(limit))]
        if not items:
            raise BenchmarkError("--limit resultou em zero itens.")
    reports_dir = cfg.ensure_dir("paths.reports_dir")
    previous: dict[str, Any] | None = None
    if compare_tag:
        prev_path = reports_dir / f"benchmark_{compare_tag}.json"
        if prev_path.exists():
            try:
                previous = read_json(prev_path)
            except Exception as exc:
                warnings.append(f"Não foi possível ler o relatório de comparação {prev_path}: {exc}")
        else:
            warnings.append(f"Relatório de comparação não encontrado: {prev_path}. Rode o benchmark '{compare_tag}' antes.")
    elif compare_tag == "":
        previous = None

    engine = RagEngine(cfg, retriever, llm)
    rows: list[dict[str, Any]] = []
    started = time.perf_counter()
    for idx, item in enumerate(items, start=1):
        if progress:
            progress(f"[{idx}/{len(items)}] {item['question'][:90]}")
        rag = engine.answer(item["question"], top_k=top_k_eff)
        judge_scores: dict[str, Any] | None = None
        if use_judge:
            judge_scores = run_judge(cfg, llm, item, rag)
        row = score_item(item, rag, judge_scores)
        rows.append(row)
    duration_s = time.perf_counter() - started
    metrics = aggregate(rows)
    calibration = suggest_min_score(rows)
    comparison = _compare(metrics, previous.get("metrics", {})) if previous else []
    report: dict[str, Any] = {
        "tag": tag,
        "generated_at": now_iso(),
        "duration_s": round(duration_s, 2),
        "provider": {"backend": llm.backend, "model": llm.model},
        "retrieval": {
            "mode": str(cfg.get("retrieval.mode", "hybrid")),
            "top_k": top_k_eff,
            "min_score": float(cfg.get("retrieval.min_score", 0.0)),
            "embedding_backend": retriever.meta.get("embedding_backend"),
            "embedding_model": retriever.meta.get("embedding_model"),
            "index_chunks": retriever.meta.get("chunks"),
            "index_built_at": retriever.meta.get("built_at"),
        },
        "judge_enabled": use_judge,
        "compare_tag": compare_tag if previous else None,
        "warnings": warnings,
        "metrics": metrics,
        "min_score_calibration": calibration,
        "comparison": comparison,
        "failure_examples": [
            {"qa_id": r["qa_id"], "question": r["question"], "failure_reasons": r["failure_reasons"], "answer": r["answer"]}
            for r in rows
            if not r["passed"]
        ][:20],
        "items": rows,
    }
    stamp = timestamp_slug()
    write_json(reports_dir / f"benchmark_{tag}_{stamp}.json", report)
    write_json(reports_dir / f"benchmark_{tag}.json", report)
    markdown = render_markdown(cfg, report)
    (reports_dir / f"benchmark_{tag}_{stamp}.md").write_text(markdown + "\n", encoding="utf-8")
    (reports_dir / f"benchmark_{tag}.md").write_text(markdown + "\n", encoding="utf-8")
    report["report_paths"] = {
        "json": str(reports_dir / f"benchmark_{tag}.json"),
        "markdown": str(reports_dir / f"benchmark_{tag}.md"),
    }
    return report


# ---------------------------------------------------------------------------
# Relatório Markdown
# ---------------------------------------------------------------------------
_METRIC_LABELS: list[tuple[str, str, str]] = [
    ("pass_rate", "Taxa de aprovação geral", "pct"),
    ("answerable_pass_rate", "Aprovação em perguntas respondíveis", "pct"),
    ("unanswerable_pass_rate", "Acerto em perguntas sem resposta (recusa)", "pct"),
    ("false_refusal_rate", "Taxa de recusa indevida", "pct"),
    ("retrieval_hit_rate", "Retrieval Hit@k", "pct"),
    ("retrieval_mrr", "MRR de recuperação", "num"),
    ("citation_hit_rate", "Citação da fonte correta", "pct"),
    ("citation_valid_rate", "Respostas com citação válida e sem citação inexistente", "pct"),
    ("token_recall_mean", "Recall de tokens da referência (média)", "pct"),
    ("token_f1_mean", "F1 de tokens (média)", "pct"),
    ("exact_match_rate", "Exact match (média)", "pct"),
    ("judge_faithfulness_mean", "Juiz — fidelidade (1–5)", "num"),
    ("judge_correctness_mean", "Juiz — correção (1–5)", "num"),
    ("judge_citation_quality_mean", "Juiz — qualidade das citações (1–5)", "num"),
    ("latency_retrieval_mean_ms", "Latência de recuperação (média, ms)", "ms"),
    ("latency_generation_mean_ms", "Latência de geração (média, ms)", "ms"),
    ("latency_total_p95_ms", "Latência total (p95, ms)", "ms"),
    ("tokens_per_second_mean", "Tokens/s na geração (média)", "num"),
]


def _fmt(value: Any, kind: str) -> str:
    if value is None:
        return "—"
    if kind == "pct":
        return f"{100 * float(value):.1f}%"
    if kind == "ms":
        return f"{float(value):.0f} ms"
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)


def render_markdown(cfg: Config, report: dict[str, Any]) -> str:
    metrics = report["metrics"]
    provider = report["provider"]
    retrieval = report["retrieval"]
    labels = {k: (label, kind) for k, label, kind in _METRIC_LABELS}
    lines: list[str] = []
    lines.append(f"# Benchmark — `{report['tag']}`")
    lines.append("")
    lines.append(f"Gerado em {report['generated_at']} · duração {report['duration_s']} s")
    lines.append("")
    lines.append("| Item | Valor |")
    lines.append("|---|---|")
    lines.append(f"| LLM | `{provider['backend']}` / `{provider['model']}` |")
    lines.append(f"| Embeddings | `{retrieval.get('embedding_backend')}` / `{retrieval.get('embedding_model')}` |")
    lines.append(f"| Índice | {retrieval.get('index_chunks')} chunks · construído em {retrieval.get('index_built_at')} |")
    lines.append(
        f"| Recuperação | modo={retrieval.get('mode', 'hybrid')} · top_k={retrieval.get('top_k')} · min_score={retrieval.get('min_score')} |"
    )
    lines.append(f"| Juiz local | {'ativado' if report['judge_enabled'] else 'desativado'} |")
    lines.append(
        f"| Itens | {metrics['total']} ({metrics['answerable_total']} respondíveis, {metrics['unanswerable_total']} sem resposta) |"
    )
    lines.append("")
    if provider["backend"] == "mock":
        lines.append(
            "> **Aviso:** este relatório foi gerado com o backend `mock` (extrativo, sem LLM real). "
            "Os números validam o encanamento, não a qualidade de um modelo."
        )
        lines.append("")
    lines.append("## Métricas")
    lines.append("")
    lines.append("| Métrica | Valor |")
    lines.append("|---|---|")
    for key, label, kind in _METRIC_LABELS:
        value = metrics.get(key)
        if value is None:
            continue
        extra = ""
        if key.startswith("judge_"):
            extra = ""
        lines.append(f"| {label} | {_fmt(value, kind)} |")
    lines.append("")
    if metrics.get("judge_errors"):
        lines.append(f"Erros do juiz: {metrics['judge_errors']} (ver JSON).")
        lines.append("")
    if report.get("min_score_calibration"):
        cal = report["min_score_calibration"]
        lines.append("## Calibração de `retrieval.min_score`")
        lines.append("")
        if cal.get("recommended_min_score") is not None:
            lines.append(
                f"- Corte sugerido (`MIN_SCORE` / `retrieval.min_score`): **`{cal['recommended_min_score']:.4f}`** "
                f"(respondíveis mantidas: {100 * cal['expected_answerable_kept']:.1f}%, "
                f"sem resposta bloqueadas antes do LLM: {100 * cal['expected_unanswerable_blocked']:.1f}%)."
            )
            lines.append(
                f"- Distribuição de cosseno máximo: respondíveis min={cal['answerable_min']:.4f} / "
                f"mediana={cal['answerable_median']:.4f} vs sem resposta max={cal['unanswerable_max']:.4f}."
            )
            if not cal.get("separable"):
                lines.append("- Observação: há sobreposição entre os scores; mantenha o corte conservador ou revise o corpus/chunking.")
        else:
            lines.append(
                f"- Respondíveis ({cal['answerable_count']}): cosseno máximo min={cal['answerable_min']:.4f}, "
                f"mediana={cal['answerable_median']:.4f}."
            )
            if cal.get("note"):
                lines.append(f"- {cal['note']}")
        lines.append("")
    if report.get("comparison"):
        lines.append(f"## Comparação com `{report.get('compare_tag')}`")
        lines.append("")
        lines.append("| Métrica | Baseline | Atual | Δ |")
        lines.append("|---|---|---|---|")
        for comp in report["comparison"]:
            label, kind = labels.get(comp["metric"], (comp["metric"], "num"))
            delta = comp["delta"]
            if kind == "pct":
                delta_txt = f"{100 * delta:+.1f} p.p."
            elif kind == "ms":
                delta_txt = f"{delta:+.0f} ms"
            else:
                delta_txt = f"{delta:+.2f}"
            lines.append(
                f"| {label} | {_fmt(comp['baseline'], kind)} | {_fmt(comp['current'], kind)} | {delta_txt} |"
            )
        lines.append("")
    if report.get("warnings"):
        lines.append("## Avisos")
        lines.append("")
        for warning in report["warnings"]:
            lines.append(f"- {warning}")
        lines.append("")
    max_rows = int(cfg.get("benchmark.max_table_rows", 30))
    lines.append("## Itens avaliados")
    lines.append("")
    lines.append("| # | Origem | Passou? | Pergunta | Recuperou? | Citou fonte? | Recall | Motivo(s) da falha |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for idx, row in enumerate(report["items"][:max_rows], start=1):
        question = str(row["question"]).replace("|", "\\|")
        if len(question) > 95:
            question = question[:92] + "…"
        answer_preview = "—"
        if row["answer"] and not row["passed"]:
            answer_preview = "ver JSON"
        reasons = "; ".join(row["failure_reasons"]).replace("|", "\\|") or "—"
        if len(reasons) > 110:
            reasons = reasons[:107] + "…"
        hit = "—" if row.get("retrieval_hit") is None else ("sim" if row["retrieval_hit"] else "não")
        cited = "—" if row.get("citation_hit") is None else ("sim" if row["citation_hit"] else "não")
        recall = "—" if row.get("token_recall") is None else f"{100 * row['token_recall']:.0f}%"
        origin = "sem resp." if row["unanswerable"] else str(row.get("origin") or "—")
        lines.append(
            f"| {idx} | {origin} | {'✅' if row['passed'] else '❌'} | {question} | {hit} | {cited} | {recall} | {reasons} |"
        )
    if len(report["items"]) > max_rows:
        lines.append(f"\nMostrando {max_rows} de {len(report['items'])} itens. O JSON contém todos.")
        _ = answer_preview
    lines.append("")
    lines.append(
        "> `—` = métrica não aplicável. Itens `silver` foram gerados automaticamente pelo LLM local; "
        "para conclusões confiáveis, valide um conjunto manual em `data/eval/manual_qa.jsonl`."
    )
    lines.append("")
    return "\n".join(lines)
