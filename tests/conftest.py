"""Fixtures compartilhadas: projeto temporário isolado com backend mock + embeddings hashing."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from llm_lab.config import ENV_OVERRIDES, load_config  # noqa: E402

SAMPLE_DOCS: dict[str, str] = {
    "politica_ferias.txt": (
        "Política de Férias da Instituição\n\n"
        "A política de férias garante trinta dias corridos de descanso remunerado por ano para todos os empregados efetivos. "
        "O período de férias deve ser solicitado com antecedência mínima de trinta dias ao gestor imediato. "
        "É permitido vender até dez dias de férias, desde que haja concordância formal do empregado e do gestor. "
        "As férias coletivas são comunicadas com sessenta dias de antecedência ao setor de recursos humanos."
    ),
    "procedimento_backup.txt": (
        "Procedimento de Backup dos Servidores\n\n"
        "O procedimento de backup executa cópias completas todos os domingos às vinte e duas horas. "
        "Cópias incrementais são realizadas de segunda a sábado, sempre às vinte e duas horas. "
        "As cópias são mantidas por noventa dias em fita magnética e por trinta dias em disco. "
        "O teste de restauração deve ser feito trimestralmente pela equipe de infraestrutura."
    ),
    "norma_reembolso.txt": (
        "Norma de Reembolso de Despesas\n\n"
        "A norma de reembolso autoriza despesas de alimentação até o limite de cento e vinte reais por dia. "
        "Despesas de transporte urbano são reembolsadas mediante recibo e justificativa de deslocamento. "
        "A solicitação de reembolso deve ser enviada em até quinze dias após a viagem. "
        "Hospedagem em outra cidade é reembolsada apenas com autorização prévia da diretoria."
    ),
    "manual_estacionamento.txt": (
        "Manual do Estacionamento\n\n"
        "O manual do estacionamento informa que as vagas do andar térreo são reservadas para visitantes e entregadores. "
        "As vagas do segundo andar são destinadas aos empregados com autorização anual. "
        "O uso do estacionamento é gratuito, mas o veículo deve ser cadastrado na portaria. "
        "Bicicletas devem ser guardadas no bicicletário coberto próximo à entrada principal."
    ),
    "guia_atendimento.txt": (
        "Guia de Atendimento ao Cliente\n\n"
        "O guia de atendimento define que chamados críticos devem ser respondidos em até duas horas. "
        "Chamados de prioridade média devem ser atendidos em até um dia útil. "
        "Todo chamado encerrado recebe uma pesquisa de satisfação enviada por correio eletrônico. "
        "O cliente pode reabrir o chamado em até sete dias após o encerramento."
    ),
}

# Variáveis de ambiente que não devem vazar entre o ambiente do desenvolvedor e os testes.
_ENV_KEYS = list(ENV_OVERRIDES.keys()) + ["LLM_LAB_CONFIG", "LAB_ROOT", "LAB_DEBUG"]


def write_sample_docs(raw_dir: Path, docs: dict[str, str] | None = None) -> list[Path]:
    raw = raw_dir / "txt"
    raw.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for name, content in (docs or SAMPLE_DOCS).items():
        path = raw / name
        path.write_text(content, encoding="utf-8")
        written.append(path)
    return written


@pytest.fixture
def lab(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Raiz temporária do laboratório com config mock/hashing, prompts e UI copiados."""
    for key in _ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    root = tmp_path / "lab"
    (root / "configs").mkdir(parents=True)
    data: dict[str, Any] = yaml.safe_load((REPO_ROOT / "configs" / "lab.yaml").read_text(encoding="utf-8"))
    data["llm"]["backend"] = "mock"
    data["embeddings"]["backend"] = "hashing"
    data["qa"]["max_chunks_per_split"] = 20
    data["qa"]["questions_per_chunk"] = 1
    data["training"]["device"] = "cpu"
    (root / "configs" / "lab.yaml").write_text(
        yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    shutil.copytree(REPO_ROOT / "prompts", root / "prompts")
    shutil.copytree(REPO_ROOT / "app", root / "app")
    for sub in (
        "data/raw/pdf",
        "data/raw/epub",
        "data/raw/txt",
        "data/eval",
        "data/interim",
        "data/processed",
    ):
        (root / sub).mkdir(parents=True, exist_ok=True)
    write_sample_docs(root / "data" / "raw")
    return root


@pytest.fixture
def cfg(lab: Path):
    config_path = lab / "configs" / "lab.yaml"
    return load_config(config_path, root=lab, env_file=False)
