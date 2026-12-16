"""Testes da CLI (pipeline mock via comandos) e do módulo de download (sem rede)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from llm_lab import download as download_mod
from llm_lab.cli import main
from llm_lab.doctor import run_doctor
from llm_lab.utils import read_json


def _run(lab: Path, *cli_args: str) -> int:
    return main(["--config", str(lab / "configs" / "lab.yaml"), "--root", str(lab), *cli_args])


def test_cli_full_mock_pipeline(lab: Path, capsys) -> None:
    assert _run(lab, "ingest") == 0
    out = capsys.readouterr().out
    assert "Ingestão concluída" in out and "Próximo passo" in out and "llm-lab prepare" in out

    assert _run(lab, "prepare") == 0
    out = capsys.readouterr().out
    assert "Preparação concluída" in out and "llm-lab index" in out

    assert _run(lab, "index") == 0
    out = capsys.readouterr().out
    assert "Índice vetorial construído" in out and "hashing" in out

    assert _run(lab, "generate-qa", "--quiet") == 0
    out = capsys.readouterr().out
    assert "Geração de QA concluída" in out and "llm-lab train --stage domain" in out

    assert _run(lab, "status") == 0
    out = capsys.readouterr().out
    assert "ingestão:" in out and "índice:" in out and "QA silver:" in out and "backend=mock" in out

    # template de QA manual: stdout e arquivo
    assert _run(lab, "manual-qa-template") == 0
    assert '"question"' in capsys.readouterr().out
    target = lab / "data" / "eval" / "manual_qa.jsonl"
    assert _run(lab, "manual-qa-template", "--output", str(target)) == 0
    assert target.exists() and '"unanswerable": true' in target.read_text(encoding="utf-8")
    assert _run(lab, "manual-qa-template", "--output", str(target)) == 1
    assert "já existe" in capsys.readouterr().err
    assert _run(lab, "manual-qa-template", "--output", str(target), "--force") == 0
    capsys.readouterr()

    # remove o template copiado (tem placeholders) e roda benchmarks com o silver
    target.unlink()
    assert _run(lab, "benchmark", "--tag", "baseline", "--quiet") == 0
    out = capsys.readouterr().out
    assert "Resultado do benchmark 'baseline'" in out
    assert "Relatórios:" in out
    reports = lab / "artifacts" / "reports"
    assert (reports / "benchmark_baseline.json").exists()
    report = read_json(reports / "benchmark_baseline.json")
    assert report["provider"]["backend"] == "mock"
    assert report["metrics"]["total"] == 1 and report["metrics"]["passed"] == 1

    assert _run(lab, "benchmark", "--tag", "final", "--compare", "baseline", "--quiet") == 0
    out = capsys.readouterr().out
    assert "Comparação com 'baseline'" in out
    final = read_json(reports / "benchmark_final.json")
    assert final["compare_tag"] == "baseline" and final["comparison"]

    # modo offline: benchmark com backend offline retorna erro amigável
    assert _run(lab, "chat", "-q", "Quantos dias de férias?") == 0
    out = capsys.readouterr().out
    assert "Assistente>" in out and "[S1]" in out and "Fontes recuperadas" in out


def test_cli_error_handling(lab: Path, capsys) -> None:
    # config inexistente -> código 2 e mensagem didática
    code = main(["--config", str(lab / "configs" / "nao_existe.yaml"), "--root", str(lab), "status"])
    assert code == 2
    assert "não encontrado" in capsys.readouterr().err

    # comando que falha (sem índice) -> código 1, mensagem sem traceback
    code = _run(lab, "chat", "-q", "Pergunta?")
    assert code == 1
    err = capsys.readouterr().err
    assert "[erro]" in err and "llm-lab index" in err and "Traceback" not in err

    # validação de argumentos
    with pytest.raises(SystemExit) as exc:
        main(["comando-inexistente"])
    assert exc.value.code == 2
    with pytest.raises(SystemExit) as exc2:
        main(["--version"])
    assert exc2.value.code == 0


def test_cli_train_errors_are_friendly_without_artifacts(lab: Path, capsys) -> None:
    # Sem dataset de domínio: erro didático apontando llm-lab prepare (não precisa de torch baixado)
    code = _run(lab, "train", "--stage", "domain")
    assert code == 1
    err = capsys.readouterr().err
    assert "llm-lab prepare" in err or "dependências de treino" in err.lower() or "Dependências de treino" in err

    code = _run(lab, "merge", "--stage", "sft")
    assert code == 1
    assert "adaptador" in capsys.readouterr().err.lower()


def test_doctor_report_structure(cfg) -> None:
    report = run_doctor(cfg)
    sections = {item["section"] for item in report["checks"]}
    assert {"Sistema", "Hardware", "Python", "llama.cpp", "Modelos", "Dados", "LLM"} <= sections
    names = {item["name"] for item in report["checks"]}
    assert "Python" in names and "PyTorch" in names and "Biblioteca Vulkan" in names
    assert all(item["status"] in {"ok", "warn", "info", "fail"} for item in report["checks"])
    assert report["ok"] == (report["counts"].get("fail", 0) == 0)
    assert isinstance(json.dumps(report), str)


def test_download_module_with_fake_hub(cfg, monkeypatch) -> None:
    calls: list[dict] = []

    def fake_snapshot(**kwargs):
        calls.append(("snapshot", kwargs))
        dest = Path(kwargs["local_dir"])
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "config.json").write_text("{}", encoding="utf-8")
        (dest / "model.safetensors").write_bytes(b"pesos")
        if "modules.json" in " ".join(kwargs.get("allow_patterns", [])):
            (dest / "modules.json").write_text("{}", encoding="utf-8")
        return str(dest)

    def fake_hf_download(**kwargs):
        calls.append(("file", kwargs))
        dest = Path(kwargs["local_dir"]) / kwargs["filename"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"GGUF")
        return str(dest)

    monkeypatch.setattr(download_mod, "_import_hf", lambda: (fake_snapshot, fake_hf_download))

    base = download_mod.download_base_model(cfg, progress=lambda *_: None)
    assert base["status"] == "downloaded"
    assert (Path(base["path"]) / "config.json").exists()
    assert calls[0][0] == "snapshot" and calls[0][1]["allow_patterns"] == download_mod.BASE_ALLOW_PATTERNS
    # segunda chamada reaproveita sem rede
    reused = download_mod.download_base_model(cfg, progress=lambda *_: None)
    assert reused["status"] == "reused" and len(calls) == 1
    forced = download_mod.download_base_model(cfg, force=True, progress=lambda *_: None)
    assert forced["status"] == "downloaded" and len(calls) == 2

    gguf = download_mod.download_baseline_gguf(cfg, progress=lambda *_: None)
    assert gguf["status"] == "downloaded" and Path(gguf["path"]).read_bytes() == b"GGUF"
    assert calls[-1][0] == "file" and calls[-1][1]["filename"] == cfg.get("models.baseline_gguf_file")
    assert download_mod.download_baseline_gguf(cfg, progress=lambda *_: None)["status"] == "reused"

    emb = download_mod.download_embeddings(cfg, progress=lambda *_: None)
    assert emb["status"] == "downloaded"
    snapshot_kwargs = calls[-1][1]
    assert "onnx/*" in snapshot_kwargs["ignore_patterns"]
    assert "openvino/*" in snapshot_kwargs["ignore_patterns"]
    assert "*.safetensors" in snapshot_kwargs["allow_patterns"]

    # download_all sem flags baixa todas as partes e registra o manifesto
    results = download_mod.download_all(cfg, force=True, progress=lambda *_: None)
    assert {r["name"] for r in results} == {"base", "baseline_gguf", "embeddings"}
    manifest = read_json(cfg.cfg_path("paths.models_dir") / "downloads.json")
    assert {d["name"] for d in manifest["downloads"]} == {"base", "baseline_gguf", "embeddings"}


def test_download_error_message_is_didactic(cfg, monkeypatch) -> None:
    def failing_snapshot(**kwargs):
        raise RuntimeError("sem rede")

    monkeypatch.setattr(download_mod, "_import_hf", lambda: (failing_snapshot, failing_snapshot))
    with pytest.raises(download_mod.DownloadError, match="conexão"):
        download_mod.download_base_model(cfg, progress=lambda *_: None)
