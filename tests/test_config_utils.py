"""Testes de configuração, utilidades e funções puras de preparação."""

from __future__ import annotations

from pathlib import Path

import pytest

from llm_lab.config import ConfigError, load_config, parse_env_file
from llm_lab.prepare import chunk_text, split_document_ids
from llm_lab.utils import normalize_for_match, read_jsonl, slugify, write_jsonl
from llm_lab.embeddings import HashingEmbedder
from llm_lab.rag import parse_citations
from llm_lab.vector_store import BM25Index, VectorIndex


def test_parse_env_file_handles_comments_quotes_and_export(tmp_path: Path) -> None:
    env = tmp_path / ".env"
    env.write_text(
        "# comentário\n"
        "LLM_BACKEND=mock\n"
        'export LLM_MODEL="meu-modelo"\n'
        "LLM_TEMPERATURE=0.2\n"
        "LINHA_INVALIDA\n",
        encoding="utf-8",
    )
    values = parse_env_file(env)
    assert values == {"LLM_BACKEND": "mock", "LLM_MODEL": "meu-modelo", "LLM_TEMPERATURE": "0.2"}
    assert parse_env_file(tmp_path / "ausente.env") == {}


def test_load_config_applies_env_overrides_and_coerces_types(lab: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_BACKEND", "openai_compatible")
    monkeypatch.setenv("LLM_TEMPERATURE", "0.7")
    monkeypatch.setenv("TOP_K", "3")
    monkeypatch.setenv("MIN_SCORE", "0.55")
    cfg = load_config(lab / "configs" / "lab.yaml", root=lab, env_file=False)
    assert cfg.get("llm.backend") == "openai_compatible"
    assert cfg.get("llm.temperature") == pytest.approx(0.7)
    assert cfg.get("retrieval.top_k") == 3
    assert cfg.get("retrieval.min_score") == pytest.approx(0.55)
    assert cfg.path("data/raw") == lab / "data" / "raw"


def test_load_config_missing_file_has_didactic_message(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="não encontrado"):
        load_config(tmp_path / "nao_existe.yaml", root=tmp_path)


def test_chunk_text_respects_window_and_overlap() -> None:
    sentence = "Esta é uma frase de exemplo com informação suficiente para o chunk. "
    text = sentence * 40
    chunks = chunk_text(text, chunk_size=300, chunk_overlap=60, min_chars=50)
    assert len(chunks) >= 3
    assert all(len(c) <= 300 for c in chunks)
    assert all(len(c) >= 50 for c in chunks)
    with pytest.raises(ValueError):
        chunk_text("abc", chunk_size=30, chunk_overlap=0, min_chars=1)
    with pytest.raises(ValueError):
        chunk_text("abc", chunk_size=100, chunk_overlap=100, min_chars=1)
    assert chunk_text("   ", chunk_size=100, chunk_overlap=10, min_chars=10) == []
    assert chunk_text("texto curto", chunk_size=100, chunk_overlap=10, min_chars=5) == ["texto curto"]
    assert chunk_text("abc", chunk_size=100, chunk_overlap=10, min_chars=10) == []


def test_split_document_ids_is_deterministic_and_disjoint() -> None:
    ids = [f"doc-{i}" for i in range(10)]
    first = split_document_ids(ids, test_ratio=0.2, val_ratio=0.1, seed=42)
    second = split_document_ids(list(reversed(ids)), test_ratio=0.2, val_ratio=0.1, seed=42)
    assert first == second
    all_ids = first["train"] + first["val"] + first["test"]
    assert sorted(all_ids) == sorted(ids)
    assert len(set(all_ids)) == len(all_ids)
    assert len(first["test"]) == 2 and len(first["val"]) == 1
    assert split_document_ids(["a"], 0.2, 0.1, 42) == {"train": ["a"], "val": [], "test": []}
    two = split_document_ids(["a", "b"], 0.2, 0.1, 42)
    assert sorted(two["train"] + two["val"] + two["test"]) == ["a", "b"]
    assert two["train"] and two["val"] == []
    assert split_document_ids([], 0.2, 0.1, 42) == {"train": [], "val": [], "test": []}


def test_jsonl_and_text_utilities(tmp_path: Path) -> None:
    path = tmp_path / "dados.jsonl"
    written = write_jsonl(path, [{"a": 1}, {"b": "ção"}])
    assert written == 2
    assert read_jsonl(path) == [{"a": 1}, {"b": "ção"}]
    bad = tmp_path / "ruim.jsonl"
    bad.write_text('{"ok": true}\n{quebrado}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="linha 2"):
        read_jsonl(bad)
    assert normalize_for_match("  Política de Férias!  ") == "politica de ferias"
    assert slugify("Política de Férias 2026") == "politica-de-ferias-2026"


def test_parse_citations_tracks_valid_invalid_and_unique() -> None:
    parsed = parse_citations("Resposta [S1] e [S3] e [S1], inexistente [S9] e [S0].", n_sources=3)
    assert parsed["cited_ids"] == ["S1", "S3"]
    assert parsed["invalid_ids"] == ["S9", "S0"]
    assert parse_citations("Sem citações.", 2) == {"cited_ids": [], "invalid_ids": []}


def test_hashing_embedder_and_vector_index_search() -> None:
    embedder = HashingEmbedder(dim=256)
    vecs = embedder.encode_passages(
        [
            "O procedimento de backup executa cópias completas aos domingos.",
            "A política de férias garante trinta dias de descanso.",
            "O estacionamento tem vagas no segundo andar.",
        ]
    )
    assert vecs.shape == (3, 256)
    chunks = [
        {"chunk_id": "c0", "doc_id": "d0", "text": "backup"},
        {"chunk_id": "c1", "doc_id": "d1", "text": "ferias"},
        {"chunk_id": "c2", "doc_id": "d2", "text": "estacionamento"},
    ]
    index = VectorIndex(chunks, vecs, {"embedding_backend": "hashing"})
    results = index.search(embedder.encode_query("política de férias descanso"), top_k=2, min_score=0.0)
    assert results and results[0].chunk["chunk_id"] == "c1"
    assert results[0].citation_id == "S1"
    assert [r.rank for r in results] == list(range(len(results)))
    assert index.search(embedder.encode_query("férias"), top_k=2, min_score=0.99) == []
    with pytest.raises(ValueError):
        index.search(HashingEmbedder(dim=32).encode_query("x"), top_k=1)


def test_hybrid_search_boosts_exact_lexical_matches_and_respects_min_score() -> None:
    import numpy as np

    chunks = [
        {"chunk_id": "c0", "doc_id": "d0", "title": "Norma Geral", "text": "Procedimento padrão de atendimento."},
        {"chunk_id": "c1", "doc_id": "d1", "title": "Portaria", "text": "A portaria ART-402 define o prazo especial."},
        {"chunk_id": "c2", "doc_id": "d2", "title": "Anexo", "text": "Tabela de horários do estacionamento."},
    ]
    # Vetores idênticos em direção para c0 e c1 (c0 levemente maior na busca densa pura),
    # simulando caso em que um código exato ("ART-402") precisa do BM25 para subir ao topo.
    embeddings = np.array(
        [
            [0.85, 0.526, 0.0],
            [0.83, 0.557, 0.0],
            [0.10, 0.995, 0.0],
        ],
        dtype=np.float32,
    )
    query_vec = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    bm25 = BM25Index([c["text"] for c in chunks])
    assert bm25.score("ART-402")[1] > bm25.score("ART-402")[0]

    index = VectorIndex(chunks, embeddings, {"embedding_backend": "test"})
    dense_only = index.search(query_vec, top_k=3)
    assert dense_only[0].chunk["chunk_id"] == "c0"

    hybrid = index.search_hybrid(
        query_vec,
        "ART-402",
        top_k=3,
        min_score=0.0,
        dense_weight=0.5,
        bm25_weight=0.5,
    )
    assert hybrid[0].chunk["chunk_id"] == "c1"
    assert hybrid[0].dense_score == pytest.approx(0.83, abs=1e-3)
    assert hybrid[0].bm25_score and hybrid[0].bm25_score > 0
    assert all(hybrid[i].score >= hybrid[i + 1].score for i in range(len(hybrid) - 1))
    # min_score continua filtrando pela similaridade densa.
    assert index.search_hybrid(query_vec, "ART-402", top_k=3, min_score=0.95) == []


def test_auto_embeddings_warns_when_falling_back_to_hashing(cfg, monkeypatch, capsys) -> None:
    import builtins
    from llm_lab import embeddings as emb_mod

    cfg.data["embeddings"]["backend"] = "auto"
    monkeypatch.setattr(emb_mod, "_WARNED_AUTO_HASHING", False)
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "sentence_transformers":
            raise ImportError("missing")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    embedder = emb_mod.make_embedder(cfg)
    assert embedder.backend == "hashing"
    assert "qualidade semântica inferior" in capsys.readouterr().err
