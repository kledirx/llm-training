"""Utilidades compartilhadas: JSON/JSONL atômicos, texto, datas e hashes."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

_MISSING = object()


def now_iso() -> str:
    """Data/hora UTC em ISO 8601 (segundos)."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def timestamp_slug() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest()


def slugify(text: str, max_len: int = 48) -> str:
    """Slug ASCII simples para ids e nomes de arquivo."""
    text = strip_accents(str(text)).lower()
    text = re.sub(r"[^a-z0-9]+", "-", text).strip("-")
    return text[:max_len].strip("-") or "item"


def atomic_write_text(path: Path, content: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(content)
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def write_json(path: Path, obj: Any) -> None:
    atomic_write_text(Path(path), json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


def read_json(path: Path, default: Any = _MISSING) -> Any:
    path = Path(path)
    if not path.exists():
        if default is _MISSING:
            raise FileNotFoundError(f"Arquivo JSON não encontrado: {path}")
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> int:
    """Grava JSONL de forma atômica e devolve a quantidade de registros."""
    lines: list[str] = []
    for record in records:
        lines.append(json.dumps(record, ensure_ascii=False))
    content = "\n".join(lines) + ("\n" if lines else "")
    atomic_write_text(Path(path), content)
    return len(lines)


def read_jsonl(path: Path, skip_comments: bool = False) -> list[dict[str, Any]]:
    """Lê JSONL; erro inclui o número da linha para facilitar a correção."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Arquivo JSONL não encontrado: {path}")
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for lineno, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line or (skip_comments and line.startswith("#")):
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"JSONL inválido em {path}, linha {lineno}: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"JSONL inválido em {path}, linha {lineno}: esperado objeto JSON.")
            records.append(obj)
    return records


def strip_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def normalize_for_match(text: str) -> str:
    """Minúsculas, sem acentos, pontuação vira espaço."""
    text = strip_accents(str(text)).lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def human_chars(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f} M car."
    if n >= 1_000:
        return f"{n / 1_000:.1f} mil car."
    return f"{n} car."
