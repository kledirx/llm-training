"""Testes de ponta a ponta com backend mock + embeddings hashing (sem rede)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from llm_lab.benchmark import BenchmarkError, build_eval_items, run_benchmark
from llm_lab.constants import NO_ANSWER_TEXT
from llm_lab.ingest import ingest_documents
from llm_lab.llm import MockLLMClient
from llm_lab.prepare import load_chunks, prepare_datasets
from llm_lab.qa import build_sft_examples, generate_qa, load_manual_qa
from llm_lab.utils import read_json, read_jsonl
from llm_lab.vector_store import IndexNotFoundError, Retriever, VectorIndex, build_index, index_matches_chunks, load_index


def prepare_index(cfg) -> dict:
    ingest_documents(cfg)
    prepare_datasets(cfg)
    return build_index(cfg)


def test_index_and_retrieval_with_hashing(cfg) -> None:
    meta = prepare_index(cfg)
    assert meta["embedding_backend"] == "hashing"
    assert meta["embedding_dim"] == int(cfg.get("embeddings.hashing_dim"))
    assert meta["chunks"] == 5
    index = load_index(cfg)
    assert index_matches_chunks(cfg, index.meta) is True
    retriever = Retriever(cfg)
    results = retriever.retrieve("Qual o prazo mínimo para solicitar férias?")
    assert results
    assert results[0].chunk["title"] == "Política de Férias da Instituição"
    assert [r.rank for r in results] == list(range(len(results)))
    assert all(results[i].score >= results[i + 1].score for i in range(len(results) - 1))
    # min_score alto demais filtra tudo
    assert retriever.retrieve("férias", min_score=0.9999) == []
    with pytest.raises(IndexNotFoundError, match="llm-lab index"):
        VectorIndex.load(cfg.cfg_path("paths.index_dir") / "nao_existe")


def test_generate_qa_silver_and_sft_dataset(cfg) -> None:
    prepare_index(cfg)
    summary = generate_qa(cfg, MockLLMClient())
    assert summary["provider_backend"] == "mock"
    assert summary["pairs_by_split"]["train"] == 3
    assert summary["pairs_by_split"]["val"] == 1
    assert summary["pairs_by_split"]["test"] == 1
    assert summary["sft"]["written"]["train"] == 3
    assert summary["sft"]["written"]["val"] == 1
    qa_dir = cfg.cfg_path("paths.processed_dir") / "qa"
    assert (qa_dir / "summary.json").exists()
    pairs = read_jsonl(qa_dir / "test_pairs.jsonl")
    assert len(pairs) == 1
    pair = pairs[0]
    assert pair["source_chunk_id"] and pair["source_doc_id"]
    assert pair["question"].endswith("?") and pair["answer"]
    assert pair["unanswerable"] is False and pair["origin"] == "silver:mock"
    sft = read_jsonl(cfg.cfg_path("paths.processed_dir") / "train" / "sft_train.jsonl")
    assert len(sft) == 3
    example = sft[0]
    assert [m["role"] for m in example["messages"]] == ["system", "user", "assistant"]
    assert "CONTEXTO" in example["messages"][1]["content"]
    assert "[S2]" in example["messages"][1]["content"]  # inclui distratores
    cite_match = re.search(r"Fontes: \[(S\d+)\]$", example["messages"][2]["content"])
    assert cite_match is not None
    assert f"[{cite_match.group(1)}]" in example["messages"][1]["content"]


def test_build_sft_examples_generates_refusals_from_other_documents(cfg) -> None:
    prepare_index(cfg)
    train_chunks = load_chunks(cfg, "train")
    pairs = [
        {
            "qa_id": f"q-{i}",
            "question": f"Pergunta sobre {c['title']}?",
            "answer": f"Resposta baseada em {c['title']}.",
            "source_doc_id": c["doc_id"],
            "source_chunk_id": c["chunk_id"],
            "unanswerable": False,
        }
        for i, c in enumerate(train_chunks)
    ]
    # Com 4+ itens ou ratio mais alto, sintetiza exemplos de recusa com trechos de outros docs
    cfg.data["qa"]["sft_refusal_ratio"] = 0.34
    stats = build_sft_examples(cfg, {"train": pairs, "val": []})
    assert stats["refusals"]["train"] == 1
    assert stats["written"]["train"] == 4
    sft = read_jsonl(cfg.cfg_path("paths.processed_dir") / "train" / "sft_train.jsonl")
    refusals = [ex for ex in sft if ex.get("unanswerable")]
    assert len(refusals) == 1
    assert refusals[0]["messages"][2]["content"] == NO_ANSWER_TEXT
    assert "Fontes:" not in refusals[0]["messages"][2]["content"]


def test_manual_qa_loading_and_eval_item_merge(cfg) -> None:
    prepare_index(cfg)
    chunks = load_chunks(cfg, "test")
    test_chunk = chunks[0]
    eval_path = cfg.cfg_path("paths.eval_dir") / "manual_qa.jsonl"
    lines = [
        "# comentário ignorado",
        json.dumps(
            {
                "question": "Pergunta manual respondível?",
                "answer": "Resposta de referência.",
                "source_doc_id": test_chunk["doc_id"],
                "source_chunk_id": test_chunk["chunk_id"],
                "unanswerable": False,
            },
            ensure_ascii=False,
        ),
        json.dumps({"question": "Pergunta sem resposta no corpus?", "answer": "", "unanswerable": True}),
        json.dumps({"question": "abc", "answer": "x"}),
        json.dumps({"question": "Sem resposta preenchida?", "answer": ""}),
        json.dumps({"question": "Pergunta manual sem fonte?", "answer": "Outra resposta."}),
    ]
    eval_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    items, warnings = load_manual_qa(cfg)
    assert len(items) == 3
    assert items[0]["origin"] == "manual" and items[0]["qa_id"].startswith("manual-")
    assert items[1]["unanswerable"] is True
    assert any("answer" in w for w in warnings)
    assert any("sem source_doc_id" in w for w in warnings)
    merged, merge_warnings = build_eval_items(cfg)
    assert len(merged) == 3  # ainda sem silver test
    assert merged[0]["origin"] == "manual"
    # QA manual tem prioridade e duplicatas normalizadas são removidas
    generate_qa(cfg, MockLLMClient(), splits=("test",))
    merged2, _ = build_eval_items(cfg)
    silver_questions = read_jsonl(cfg.cfg_path("paths.processed_dir") / "qa" / "test_pairs.jsonl")
    assert len(silver_questions) == 1
    keys = [m["question"].lower() for m in merged2]
    assert len(keys) == len(set(keys))
    assert len(merged2) == 4  # 3 manuais + 1 silver
    assert any(m["origin"] == "silver" for m in merged2)


def test_benchmark_with_mock_generates_reports_and_comparison(cfg) -> None:
    prepare_index(cfg)
    generate_qa(cfg, MockLLMClient())
    # pergunta sem resposta no corpus (deve ser recusada pelo mock)
    eval_path = cfg.cfg_path("paths.eval_dir") / "manual_qa.jsonl"
    eval_path.write_text(
        json.dumps(
            {"question": "Qual é a previsão do tempo em Marte para amanhã?", "answer": "", "unanswerable": True},
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    retriever = Retriever(cfg)
    llm = MockLLMClient()
    report = run_benchmark(cfg, retriever, llm, "baseline")
    metrics = report["metrics"]
    assert metrics["total"] == 2
    assert metrics["answerable_total"] == 1
    assert metrics["unanswerable_total"] == 1
    assert metrics["passed"] == 2  # o mock deve acertar o par silver e recusar a pergunta sem resposta
    assert metrics["pass_rate"] == 1.0
    assert metrics["retrieval_hit_rate"] == 1.0
    assert metrics["citation_hit_rate"] == 1.0
    assert metrics["unanswerable_pass_rate"] == 1.0
    assert report["retrieval"]["mode"] == "hybrid"
    assert report["min_score_calibration"] is not None
    assert report["min_score_calibration"]["recommended_min_score"] is not None
    reports_dir = cfg.cfg_path("paths.reports_dir")
    assert (reports_dir / "benchmark_baseline.json").exists()
    assert (reports_dir / "benchmark_baseline.md").exists()
    assert list(reports_dir.glob("benchmark_baseline_*.json"))
    saved = read_json(reports_dir / "benchmark_baseline.json")
    assert saved["metrics"]["total"] == 2
    md = (reports_dir / "benchmark_baseline.md").read_text(encoding="utf-8")
    assert "# Benchmark — `baseline`" in md
    assert "Calibração de `retrieval.min_score`" in md
    assert "backend `mock`" in md

    # Segunda execução comparando com o baseline
    final = run_benchmark(cfg, retriever, llm, "final", compare_tag="baseline")
    assert final["compare_tag"] == "baseline"
    assert final["comparison"], "deveria haver linhas de comparação"
    assert any(row["metric"] == "pass_rate" for row in final["comparison"])
    assert "Comparação com `baseline`" in (reports_dir / "benchmark_final.md").read_text(encoding="utf-8")

    # comparar com tag inexistente gera aviso, não erro
    missing = run_benchmark(cfg, retriever, llm, "outra", compare_tag="nao-existe", limit=1)
    assert any("não encontrado" in w for w in missing["warnings"])
    assert missing["metrics"]["total"] == 1

    # tag inválida e limite zero
    with pytest.raises(BenchmarkError):
        run_benchmark(cfg, retriever, llm, "tag inválida!")
    with pytest.raises(BenchmarkError):
        run_benchmark(cfg, retriever, llm, "zero", limit=0)


def test_benchmark_without_eval_items_has_clear_error(cfg) -> None:
    prepare_index(cfg)
    with pytest.raises(BenchmarkError, match="Nenhum item de avaliação"):
        build_eval_items(cfg)
