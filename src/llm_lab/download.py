"""Download dos modelos do laboratório via Hugging Face Hub (feito uma única vez).

Depois do download, todo o laboratório funciona 100% offline:
- modelo base em transformers (para LoRA/merge);
- GGUF baseline quantizado (para llama-server e comparação);
- modelo de embeddings multilíngue (E5 small).
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from .config import Config
from .utils import now_iso, write_json

BASE_ALLOW_PATTERNS = [
    "*.json",
    "*.safetensors",
    "*.txt",
    "*.model",
]

EMBEDDING_ALLOW_PATTERNS = [
    "*.json",
    "*.txt",
    "*.safetensors",
    "*.model",
    "*.py",
]

EMBEDDING_IGNORE_PATTERNS = [
    "*.bin",
    "*.h5",
    "*.msgpack",
    "*.onnx",
    "*.ot",
    "*.tflite",
    "onnx/*",
    "openvino/*",
    "*openvino*",
    ".eval_results/*",
]


class DownloadError(RuntimeError):
    """Falha ao baixar um artefato do Hugging Face Hub."""


def _import_hf() -> tuple[Any, Any]:
    try:
        from huggingface_hub import hf_hub_download, snapshot_download
    except ImportError as exc:  # pragma: no cover - depende do ambiente
        raise DownloadError(
            "huggingface_hub não está instalado. Rode: bash scripts/01_bootstrap.sh "
            "ou pip install -r requirements/base.txt"
        ) from exc
    return snapshot_download, hf_hub_download


def _has_safetensors(directory: Path) -> bool:
    return any(p.suffix == ".safetensors" and p.stat().st_size > 0 for p in directory.glob("*.safetensors"))


def _base_ready(directory: Path) -> bool:
    return (directory / "config.json").exists() and _has_safetensors(directory)


def _embeddings_ready(directory: Path) -> bool:
    has_config = any(
        (directory / name).exists()
        for name in ("modules.json", "config.json", "config_sentence_transformers.json")
    )
    return has_config and _has_safetensors(directory)


def _human_size(num_bytes: int) -> str:
    if num_bytes >= 1_000_000_000:
        return f"{num_bytes / 1_000_000_000:.2f} GB"
    if num_bytes >= 1_000_000:
        return f"{num_bytes / 1_000_000:.1f} MB"
    return f"{num_bytes / 1_000:.0f} kB"


def download_base_model(cfg: Config, *, force: bool = False, progress: Any = print) -> dict[str, Any]:
    """Baixa o modelo base Instruct (safetensors + tokenizer) para uso em treino/merge."""
    repo_id = str(cfg.get("models.base_model_id"))
    dest = cfg.cfg_path("models.base_model_dir")
    if not force and _base_ready(dest):
        progress(f"[download] modelo base já existe em {dest} (use --force para baixar de novo).")
        return {"name": "base", "repo_id": repo_id, "path": str(dest), "status": "reused"}
    snapshot_download, _ = _import_hf()
    if force and dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)
    progress(f"[download] baixando modelo base {repo_id} -> {dest} ...")
    try:
        snapshot_download(
            repo_id=repo_id,
            local_dir=str(dest),
            allow_patterns=BASE_ALLOW_PATTERNS,
        )
    except Exception as exc:
        raise DownloadError(
            f"Falha ao baixar o modelo base '{repo_id}': {exc}\n"
            "Verifique sua conexão com a internet, espaço em disco (~4 GB) e se o repositório "
            "existe no Hugging Face (opcionalmente configure HF_TOKEN no .env)."
        ) from exc
    if not _base_ready(dest):
        raise DownloadError(
            f"O download do modelo base terminou, mas {dest} não contém config.json + *.safetensors."
        )
    progress(f"[download] modelo base pronto em {dest}")
    return {"name": "base", "repo_id": repo_id, "path": str(dest), "status": "downloaded"}


def download_baseline_gguf(cfg: Config, *, force: bool = False, progress: Any = print) -> dict[str, Any]:
    """Baixa o GGUF baseline oficial quantizado (Q4_K_M) para llama-server."""
    repo_id = str(cfg.get("models.baseline_gguf_repo"))
    filename = str(cfg.get("models.baseline_gguf_file"))
    dest = cfg.cfg_path("models.baseline_gguf_path")
    if not force and dest.exists() and dest.stat().st_size > 0:
        progress(f"[download] GGUF baseline já existe em {dest} (use --force para baixar de novo).")
        return {"name": "baseline_gguf", "repo_id": repo_id, "file": filename, "path": str(dest), "status": "reused"}
    _, hf_hub_download = _import_hf()
    dest.parent.mkdir(parents=True, exist_ok=True)
    if force and dest.exists():
        dest.unlink()
    progress(f"[download] baixando GGUF baseline {repo_id}/{filename} (~1 GB) ...")
    try:
        hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            local_dir=str(dest.parent),
        )
    except Exception as exc:
        raise DownloadError(
            f"Falha ao baixar o GGUF '{repo_id}/{filename}': {exc}\n"
            "Verifique conexão, espaço em disco (~1 GB) e o nome do arquivo em "
            f"{cfg.get('models.baseline_gguf_repo')}."
        ) from exc
    if not dest.exists():
        raise DownloadError(
            f"O arquivo {filename} não foi encontrado em {dest.parent} após o download."
        )
    progress(f"[download] GGUF baseline pronto: {dest} ({_human_size(dest.stat().st_size)})")
    return {
        "name": "baseline_gguf",
        "repo_id": repo_id,
        "file": filename,
        "path": str(dest),
        "status": "downloaded",
    }


def download_embeddings(cfg: Config, *, force: bool = False, progress: Any = print) -> dict[str, Any]:
    """Baixa o modelo de embeddings (E5 multilingual small) sem arquivos ONNX/OpenVINO."""
    repo_id = str(cfg.get("embeddings.model_id"))
    dest = cfg.cfg_path("embeddings.model_dir")
    if not force and _embeddings_ready(dest):
        progress(f"[download] modelo de embeddings já existe em {dest} (use --force para baixar de novo).")
        return {"name": "embeddings", "repo_id": repo_id, "path": str(dest), "status": "reused"}
    snapshot_download, _ = _import_hf()
    if force and dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)
    progress(f"[download] baixando embeddings {repo_id} -> {dest} ...")
    try:
        snapshot_download(
            repo_id=repo_id,
            local_dir=str(dest),
            allow_patterns=EMBEDDING_ALLOW_PATTERNS,
            ignore_patterns=EMBEDDING_IGNORE_PATTERNS,
        )
    except Exception as exc:
        raise DownloadError(
            f"Falha ao baixar o modelo de embeddings '{repo_id}': {exc}\n"
            "Verifique conexão e espaço em disco (~0,5 GB). Alternativa sem download: "
            "EMBEDDING_BACKEND=hashing (qualidade inferior, apenas para testar o encanamento)."
        ) from exc
    if not _embeddings_ready(dest):
        raise DownloadError(
            f"O download dos embeddings terminou, mas {dest} não contém os arquivos esperados. "
            "Tente novamente com --force."
        )
    progress(f"[download] modelo de embeddings pronto em {dest}")
    return {"name": "embeddings", "repo_id": repo_id, "path": str(dest), "status": "downloaded"}


def download_all(
    cfg: Config,
    *,
    base: bool = False,
    gguf: bool = False,
    embeddings: bool = False,
    force: bool = False,
    progress: Any = print,
) -> list[dict[str, Any]]:
    """Baixa as partes pedidas; se nenhuma for marcada, baixa todas."""
    if not (base or gguf or embeddings):
        base = gguf = embeddings = True
    results: list[dict[str, Any]] = []
    if base:
        results.append(download_base_model(cfg, force=force, progress=progress))
    if gguf:
        results.append(download_baseline_gguf(cfg, force=force, progress=progress))
    if embeddings:
        results.append(download_embeddings(cfg, force=force, progress=progress))
    versions_path = cfg.cfg_path("paths.models_dir") / "downloads.json"
    versions_path.parent.mkdir(parents=True, exist_ok=True)
    previous: list[dict[str, Any]] = []
    if versions_path.exists():
        try:
            import json

            previous = json.loads(versions_path.read_text(encoding="utf-8")).get("downloads", [])
        except Exception:
            previous = []
    merged: dict[str, dict[str, Any]] = {str(item.get("name")): item for item in previous if isinstance(item, dict)}
    for item in results:
        merged[str(item["name"])] = {**item, "updated_at": now_iso()}
    write_json(versions_path, {"downloads": list(merged.values())})
    return results
