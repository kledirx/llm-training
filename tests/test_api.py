"""Testes da API Web (FastAPI/TestClient) com pipeline mock + hashing."""

from __future__ import annotations

import json
from pathlib import Path

import yaml
from fastapi.testclient import TestClient

from llm_lab.api import create_app
from llm_lab.ingest import ingest_documents
from llm_lab.prepare import prepare_datasets
from llm_lab.vector_store import build_index


def build_pipeline(cfg) -> None:
    ingest_documents(cfg)
    prepare_datasets(cfg)
    build_index(cfg)


def make_client(lab: Path) -> TestClient:
    app = create_app(config_path=str(lab / "configs" / "lab.yaml"), root=str(lab))
    return TestClient(app)


def test_health_and_chat_before_index_returns_409(cfg, lab: Path) -> None:
    client = make_client(lab)
    health = client.get("/api/health")
    assert health.status_code == 200
    data = health.json()
    assert data["status"] == "ok"
    assert data["index"]["exists"] is False
    assert "llm-lab index" in data["index"]["hint"]
    assert data["llm"]["reachable"] is True
    assert data["llm"]["backend"] == "mock"
    assert data["config"]["llm_backend"] == "mock"
    assert data["config"]["embedding_backend"] == "hashing"

    resp = client.post("/api/chat", json={"message": "Qual o procedimento de backup?"})
    assert resp.status_code == 409
    assert "llm-lab index" in resp.json()["detail"]

    # A interface estática é servida localmente
    page = client.get("/")
    assert page.status_code == 200
    assert "Laboratório de Modelo Local" in page.text
    assert "/static/app.js" in page.text
    js = client.get("/static/app.js")
    assert js.status_code == 200
    assert "/api/chat" in js.text
    css = client.get("/static/styles.css")
    assert css.status_code == 200
    assert "cdn" not in page.text.lower()


def test_health_after_index_and_chat_roundtrip(cfg, lab: Path) -> None:
    build_pipeline(cfg)
    client = make_client(lab)
    data = client.get("/api/health").json()
    assert data["index"]["exists"] is True
    assert data["index"]["chunks"] == 5
    assert data["index"]["embedding_backend"] == "hashing"
    assert data["index"]["didactic_embeddings"] is True
    assert data["index"]["stale"] is False
    assert "warning" not in data["index"]

    resp = client.post(
        "/api/chat",
        json={
            "message": "Quantos dias de férias a política garante?",
            "history": [
                {"role": "user", "content": "Olá"},
                {"role": "assistant", "content": "Olá! Como posso ajudar?"},
            ],
        },
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    for key in (
        "question",
        "answer",
        "sources",
        "cited_sources",
        "invalid_citations",
        "refused",
        "pipeline_refused",
        "model",
        "backend",
        "usage",
        "latency_ms",
        "context_chars",
        "elapsed_ms",
    ):
        assert key in body, f"campo ausente: {key}"
    assert body["backend"] == "mock" and body["model"] == "mock-extractive"
    assert body["answer"]
    assert body["sources"], "deveria recuperar fontes"
    top = body["sources"][0]
    assert top["title"] == "Política de Férias da Instituição"
    assert top["id"] == "S1" and top["score"] > 0
    assert len(top["text"]) <= 901
    assert body["refused"] is False
    assert "[S1]" in body["answer"]
    assert body["cited_sources"] == ["S1"]
    assert body["latency_ms"]["total"] >= 0
    assert body["elapsed_ms"] >= 0

    # pergunta sem resposta no corpus: o mock recusa
    refused = client.post("/api/chat", json={"message": "Qual é a previsão do tempo em Marte para amanhã?"})
    assert refused.status_code == 200
    payload = refused.json()
    assert payload["refused"] is True
    assert "Não encontrei" in payload["answer"]


def test_chat_validation_errors(cfg, lab: Path) -> None:
    build_pipeline(cfg)
    client = make_client(lab)
    assert client.post("/api/chat", json={"message": "   "}).status_code == 422
    assert client.post("/api/chat", json={"message": "x" * 4001}).status_code == 422
    assert client.post("/api/chat", json={}).status_code == 422
    assert client.post("/api/chat", json={"message": "oi", "top_k": 0}).status_code == 422
    assert client.post("/api/chat", json={"message": "oi", "min_score": 5}).status_code == 422


def test_chat_returns_503_when_llm_offline(cfg, lab: Path) -> None:
    build_pipeline(cfg)
    config_path = lab / "configs" / "lab.yaml"
    data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    data["llm"]["backend"] = "openai_compatible"
    data["llm"]["base_url"] = "http://127.0.0.1:9/v1"
    data["llm"]["timeout_s"] = 0.5
    offline_cfg = lab / "configs" / "lab_offline.yaml"
    offline_cfg.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
    client = TestClient(create_app(config_path=str(offline_cfg), root=str(lab)))
    health = client.get("/api/health").json()
    assert health["llm"]["reachable"] is False
    resp = client.post("/api/chat", json={"message": "Quantos dias de férias?"})
    assert resp.status_code == 503
    assert "Não foi possível conectar" in resp.json()["detail"]


def test_chat_stream_sse_roundtrip(cfg, lab: Path) -> None:
    build_pipeline(cfg)
    client = make_client(lab)
    with client.stream(
        "POST",
        "/api/chat/stream",
        json={"message": "Quantos dias de férias a política garante?"},
    ) as resp:
        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers.get("content-type", "")
        raw = "".join(resp.iter_text())
    events: list[tuple[str, dict]] = []
    for frame in raw.replace("\r\n", "\n").split("\n\n"):
        if not frame.strip():
            continue
        ev_name = "message"
        data_lines = []
        for line in frame.splitlines():
            if line.startswith("event:"):
                ev_name = line[6:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].strip())
        if data_lines:
            events.append((ev_name, json.loads("\n".join(data_lines))))
    names = [name for name, _ in events]
    assert names[0] == "sources"
    assert "token" in names
    assert names[-1] == "done"
    done_payload = events[-1][1]
    assert "[S1]" in done_payload["answer"]
    assert done_payload["cited_sources"] == ["S1"]
    assert done_payload["elapsed_ms"] >= 0
