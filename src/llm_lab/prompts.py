"""Carregamento e renderização de prompts versionados em prompts/*.md."""

from __future__ import annotations

from pathlib import Path

from .config import Config


class PromptError(RuntimeError):
    """Prompt ausente ou com placeholders inválidos."""


def prompt_path(cfg: Config, key: str) -> Path:
    raw = cfg.get(key, None)
    if raw is None:
        raise PromptError(f"Prompt não configurado na chave '{key}' (veja a seção prompts do YAML).")
    return cfg.path(str(raw))


def load_prompt(cfg: Config, key: str) -> str:
    path = prompt_path(cfg, key)
    if not path.exists():
        raise PromptError(f"Prompt não encontrado: {path} (chave {key}).")
    return path.read_text(encoding="utf-8").strip()


def render_prompt(cfg: Config, key: str, **values: object) -> str:
    template = load_prompt(cfg, key)
    try:
        return template.format(**values)
    except KeyError as exc:
        raise PromptError(f"Placeholder ausente no prompt {key}: {exc}") from exc
    except (IndexError, ValueError) as exc:
        raise PromptError(
            f"Erro ao renderizar {key}: {exc}. Verifique chaves '{{' '}}' literais no template."
        ) from exc
