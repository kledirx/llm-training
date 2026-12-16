"""Configuração do laboratório: YAML + .env + variáveis de ambiente."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

DEFAULT_ROOT = Path(__file__).resolve().parents[2]
_MISSING = object()

# Variável de ambiente -> caminho pontuado dentro do YAML.
ENV_OVERRIDES: dict[str, tuple[str, str]] = {
    "LLM_BACKEND": ("llm", "backend"),
    "LLM_BASE_URL": ("llm", "base_url"),
    "LLM_MODEL": ("llm", "model"),
    "LLM_API_KEY": ("llm", "api_key"),
    "LLM_TEMPERATURE": ("llm", "temperature"),
    "LLM_MAX_TOKENS": ("llm", "max_tokens"),
    "LLM_TIMEOUT_S": ("llm", "timeout_s"),
    "EMBEDDING_BACKEND": ("embeddings", "backend"),
    "EMBEDDING_MODEL_ID": ("embeddings", "model_id"),
    "EMBEDDING_MODEL_DIR": ("embeddings", "model_dir"),
    "EMBEDDING_DEVICE": ("embeddings", "device"),
    "TOP_K": ("retrieval", "top_k"),
    "MIN_SCORE": ("retrieval", "min_score"),
    "TRAIN_BACKEND": ("training", "backend"),
    "TRAIN_DEVICE": ("training", "device"),
    "WEB_HOST": ("web", "host"),
    "WEB_PORT": ("web", "port"),
}


class ConfigError(RuntimeError):
    """Erro de configuração ou de caminho obrigatório ausente."""


def parse_env_file(path: Path) -> dict[str, str]:
    """Lê um .env simples (KEY=VALUE), sem dependências externas."""
    if not path.exists():
        return {}
    values: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        if key:
            values[key] = value
    return values


def _coerce(existing: Any, raw: str) -> Any:
    """Converte a string do ambiente para o tipo do valor atual do YAML."""
    if isinstance(existing, bool):
        return raw.strip().lower() in {"1", "true", "yes", "on", "sim"}
    if isinstance(existing, int) and not isinstance(existing, bool):
        return int(raw)
    if isinstance(existing, float):
        return float(raw)
    return raw


def _set_dotted(data: dict[str, Any], path: tuple[str, str], raw: str) -> None:
    section = data.setdefault(path[0], {})
    if not isinstance(section, dict):
        raise ConfigError(f"Seção '{path[0]}' inválida no YAML.")
    existing = section.get(path[1])
    section[path[1]] = _coerce(existing, raw) if existing is not None else raw


@dataclass
class Config:
    """Configuração carregada e resolvida contra a raiz do projeto."""

    root: Path
    data: dict[str, Any]
    source_path: Path

    def get(self, dotted: str, default: Any = _MISSING) -> Any:
        current: Any = self.data
        for part in dotted.split("."):
            if not isinstance(current, dict) or part not in current:
                if default is _MISSING:
                    raise ConfigError(f"Chave de configuração ausente: '{dotted}'")
                return default
            current = current[part]
        return current

    def path(self, value: str | os.PathLike[str]) -> Path:
        """Resolve um caminho (absoluto permanece; relativo é relativo à raiz)."""
        p = Path(value).expanduser()
        return p if p.is_absolute() else (self.root / p)

    def cfg_path(self, dotted: str) -> Path:
        return self.path(str(self.get(dotted)))

    def ensure_dir(self, dotted_or_path: str) -> Path:
        """Cria o diretório e o devolve. Se for chave sem barra, resolve como caminho."""
        if "/" in dotted_or_path or dotted_or_path.startswith("."):
            p = self.path(dotted_or_path)
        else:
            try:
                p = self.cfg_path(dotted_or_path)
            except ConfigError:
                p = self.path(dotted_or_path)
        p.mkdir(parents=True, exist_ok=True)
        return p


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def load_config(
    config_path: str | os.PathLike[str] | None = None,
    root: str | os.PathLike[str] | None = None,
    env_file: bool = True,
) -> Config:
    """Carrega configs/lab.yaml, aplica .env e variáveis de ambiente.

    Precedência (menor para maior): YAML < .env < variáveis de ambiente reais.
    """
    root_path = Path(root or os.environ.get("LAB_ROOT") or DEFAULT_ROOT).expanduser().resolve()
    dotenv: dict[str, str] = parse_env_file(root_path / ".env") if env_file else {}
    # Permite que bibliotecas (ex.: huggingface_hub) enxerguem chaves do .env.
    for key, value in dotenv.items():
        os.environ.setdefault(key, value)
    env = {**dotenv, **os.environ}

    chosen = config_path or env.get("LLM_LAB_CONFIG") or "configs/lab.yaml"
    cfg_file = Path(chosen).expanduser()
    if not cfg_file.is_absolute():
        cfg_file = root_path / cfg_file
    if not cfg_file.exists():
        raise ConfigError(
            f"Arquivo de configuração não encontrado: {cfg_file}\n"
            "Use --config caminho/para/arquivo.yaml ou restaure configs/lab.yaml."
        )
    try:
        data = yaml.safe_load(cfg_file.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:  # pragma: no cover - mensagem amigável
        raise ConfigError(f"YAML inválido em {cfg_file}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"O YAML em {cfg_file} deve conter um mapa na raiz.")

    for env_key, dotted in ENV_OVERRIDES.items():
        if env_key in env and env[env_key] != "":
            try:
                _set_dotted(data, dotted, env[env_key])
            except (TypeError, ValueError) as exc:
                raise ConfigError(
                    f"Valor inválido para {env_key}={env[env_key]!r} (esperado {dotted[0]}.{dotted[1]})."
                ) from exc
    return Config(root=root_path, data=data, source_path=cfg_file)


def write_config_override(cfg: Config, overrides: dict[str, dict[str, Any]], dest: Path) -> Path:
    """Utilitário para testes: grava uma cópia da configuração com overrides."""
    data = _deep_merge(cfg.data, overrides)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return dest
