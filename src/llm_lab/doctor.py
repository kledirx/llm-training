"""Diagnóstico do ambiente (hardware, drivers, Python, llama.cpp, modelos e dados).

Uso: llm-lab doctor
O comando apenas lê o sistema; não instala nem altera nada.
"""

from __future__ import annotations

import ctypes.util
import importlib
import importlib.util
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from .config import Config
from .utils import now_iso

STATUS_LABEL = {"ok": "[ ok ]", "warn": "[aviso]", "info": "[info]", "fail": "[erro]"}


def _run(cmd: list[str], timeout: float = 5.0) -> str:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return (proc.stdout or proc.stderr or "").strip()
    except Exception:
        return ""


def _mem_total_gb() -> float | None:
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                kb = int(re.findall(r"\d+", line)[0])
                return kb / (1024 * 1024)
    except Exception:
        return None
    return None


def _os_name() -> str:
    try:
        for line in Path("/etc/os-release").read_text(encoding="utf-8").splitlines():
            if line.startswith("PRETTY_NAME="):
                return line.split("=", 1)[1].strip().strip('"')
    except Exception:
        pass
    return platform.platform()


def _pkg_version(name: str) -> str | None:
    try:
        if importlib.util.find_spec(name) is None:
            return None
        module = importlib.import_module(name)
        return str(getattr(module, "__version__", "instalado"))
    except Exception:
        return None


def _parse_version(text: str) -> tuple[int, ...]:
    nums = re.findall(r"\d+", text)
    return tuple(int(n) for n in nums[:3])


def _gpu_info() -> list[str]:
    lspci = shutil.which("lspci")
    if not lspci:
        return []
    out = _run([lspci])
    found: list[str] = []
    for line in out.splitlines():
        if re.search(r"VGA compatible controller|Display controller|3D controller", line, re.I):
            found.append(line.split(":", 2)[-1].strip())
    return found


def run_doctor(cfg: Config) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []

    def add(section: str, name: str, status: str, detail: str, hint: str | None = None) -> None:
        item: dict[str, Any] = {"section": section, "name": name, "status": status, "detail": detail}
        if hint:
            item["hint"] = hint
        checks.append(item)

    # ---------------- Sistema ----------------
    add("Sistema", "Distribuição", "info", _os_name())
    add("Sistema", "Kernel", "info", platform.release())
    py_ver = sys.version_info
    py_txt = f"{py_ver.major}.{py_ver.minor}.{py_ver.micro} ({sys.executable})"
    if (3, 11) <= (py_ver.major, py_ver.minor) <= (3, 13):
        add("Sistema", "Python", "ok", py_txt)
    elif (py_ver.major, py_ver.minor) >= (3, 14):
        add(
            "Sistema",
            "Python",
            "warn",
            py_txt,
            "Python 3.14 é muito novo: o PyTorch XPU pode não ter wheel. Prefira Python 3.11–3.13 "
            "(ex.: sudo apt install python3.11 python3.11-venv) e rode scripts/01_bootstrap.sh.",
        )
    else:
        add("Sistema", "Python", "fail", py_txt, "Este projeto requer Python >= 3.11.")
    in_venv = sys.prefix != getattr(sys, "base_prefix", sys.prefix)
    add(
        "Sistema",
        "Ambiente virtual (venv)",
        "ok" if in_venv else "warn",
        f"ativo ({sys.prefix})" if in_venv else "não detectado (usando Python do sistema)",
        None if in_venv else "Ative o venv do laboratório: source .venv/bin/activate",
    )
    cpu_count = os.cpu_count() or 0
    add("Sistema", "CPUs", "ok" if cpu_count >= 4 else "warn", str(cpu_count))
    mem_gb = _mem_total_gb()
    if mem_gb is not None:
        add("Sistema", "Memória RAM", "ok" if mem_gb >= 15 else "warn", f"{mem_gb:.1f} GB")
        if mem_gb < 15:
            add("Sistema", "Memória RAM", "warn", "menos de 15 GB", "O laboratório foi dimensionado para 32 GB (mínimo prático ~16 GB).")
    try:
        usage = shutil.disk_usage(cfg.root)
        free_gb = usage.free / (1024**3)
        add(
            "Sistema",
            "Espaço livre em disco",
            "ok" if free_gb >= 20 else ("warn" if free_gb >= 10 else "fail"),
            f"{free_gb:.1f} GB livres em {cfg.root}",
            None if free_gb >= 20 else "São necessários ~15–25 GB (modelo base, GGUF, adaptadores, merged, índices).",
        )
    except OSError as exc:
        add("Sistema", "Espaço livre em disco", "warn", f"não foi possível medir: {exc}")

    # ---------------- GPU / aceleradores ----------------
    gpus = _gpu_info()
    intel_arc = any("intel" in g.lower() and ("arc" in g.lower() or "graphics" in g.lower()) for g in gpus)
    if gpus:
        for gpu in gpus:
            add("Hardware", "GPU (lspci)", "ok" if intel_arc else "info", gpu)
        if not intel_arc:
            add(
                "Hardware",
                "Intel Arc",
                "warn",
                "placa Intel Arc não identificada via lspci",
                "Este laboratório foi escrito para Intel Arc A750 (XPU + Vulkan). Em outro hardware, "
                "o treino funciona em CPU (TRAIN_DEVICE=cpu) e a inferência via Vulkan/CPU.",
            )
    else:
        add("Hardware", "GPU (lspci)", "info", "lspci ausente ou nenhuma GPU detectada")
    render_devs = sorted(str(p) for p in Path("/dev/dri").glob("renderD*")) if Path("/dev/dri").exists() else []
    add(
        "Hardware",
        "Dispositivos /dev/dri",
        "ok" if render_devs else "warn",
        ", ".join(render_devs) or "nenhum renderD* encontrado",
        None if render_devs else "Verifique se o driver de GPU está carregado (lsmod | grep -i i915|x e).",
    )
    groups_proc = _run(["id", "-nG"])
    if render_devs and "render" not in groups_proc.split():
        add("Hardware", "Grupo render", "warn", f"usuário não pertence a 'render' ({groups_proc})", "sudo usermod -aG render,video $USER e faça novo login.")

    vulkan_lib = ctypes.util.find_library("vulkan")
    add(
        "Hardware",
        "Biblioteca Vulkan",
        "ok" if vulkan_lib else "warn",
        f"libvulkan encontrada ({vulkan_lib})" if vulkan_lib else "libvulkan não encontrada",
        None if vulkan_lib else "Instale: sudo apt install libvulkan1 mesa-vulkan-drivers vulkan-tools libvulkan-dev",
    )
    vulkan_hdr = Path("/usr/include/vulkan/vulkan.h").exists()
    add(
        "Hardware",
        "Headers Vulkan (build llama.cpp)",
        "ok" if vulkan_hdr else "warn",
        "vulkan.h presente" if vulkan_hdr else "vulkan.h ausente",
        None if vulkan_hdr else "Instale libvulkan-dev (necessário para compilar o llama.cpp com Vulkan).",
    )
    if shutil.which("vulkaninfo"):
        summary = _run(["vulkaninfo", "--summary"], timeout=8.0)
        intel_dev = [ln.strip() for ln in summary.splitlines() if "deviceName" in ln and "intel" in ln.lower()]
        add(
            "Hardware",
            "vulkaninfo",
            "ok" if intel_dev else "info",
            "; ".join(intel_dev[:2]) if intel_dev else "vulkaninfo disponível (GPU Intel não listada ou Vulkan sem driver)",
        )
    else:
        add("Hardware", "vulkaninfo", "info", "vulkaninfo não instalado (opcional)", "sudo apt install vulkan-tools")

    xpu_tools = [tool for tool in ("xpu-smi", "sycl-ls", "vainfo") if shutil.which(tool)]
    add("Hardware", "Ferramentas Intel", "info", ", ".join(xpu_tools) or "xpu-smi/sycl-ls não encontrados (opcional)")
    add(
        "Hardware",
        "Ferramentas de build",
        "ok" if shutil.which("git") and shutil.which("cmake") else "warn",
        f"git={'ok' if shutil.which('git') else 'ausente'}, cmake={'ok' if shutil.which('cmake') else 'ausente'}",
    )
    if shutil.which("cmake"):
        version_txt = _run(["cmake", "--version"]).splitlines()[0] if _run(["cmake", "--version"]) else ""
        ver = _parse_version(version_txt)
        add(
            "Hardware",
            "Versão do CMake",
            "ok" if ver >= (3, 22, 1) else "warn",
            version_txt or "desconhecida",
            None if ver >= (3, 22, 1) else "O llama.cpp atual (Shaderc) exige CMake >= 3.22.1.",
        )
    compiler = shutil.which("g++") or shutil.which("clang++") or shutil.which("c++")
    add("Hardware", "Compilador C++", "ok" if compiler else "warn", compiler or "não encontrado", None if compiler else "sudo apt install build-essential")

    # ---------------- Python: pacotes ----------------
    torch_info = "não instalado"
    torch_status = "warn"
    xpu_ok = False
    if importlib.util.find_spec("torch") is not None:
        try:
            import torch  # type: ignore

            xpu_ok = bool(hasattr(torch, "xpu") and torch.xpu.is_available())
            cuda_ok = bool(torch.cuda.is_available())
            torch_info = f"torch {torch.__version__} | xpu={xpu_ok} | cuda={cuda_ok}"
            torch_status = "ok" if xpu_ok else "warn"
        except Exception as exc:
            torch_info = f"torch instalado, mas falhou ao importar: {exc}"
    else:
        torch_status = "warn"
    add(
        "Python",
        "PyTorch",
        torch_status,
        torch_info,
        None
        if xpu_ok
        else "Instale o PyTorch XPU: bash scripts/01_bootstrap.sh --xpu (ou --cpu para treinar só em CPU). "
        "Depois teste: python -c \"import torch; print(torch.xpu.is_available())\"",
    )

    packages = [
        ("yaml", "PyYAML", "base", True),
        ("numpy", "numpy", "base", True),
        ("requests", "requests", "base", True),
        ("pypdf", "pypdf", "base", True),
        ("ebooklib", "EbookLib", "base", True),
        ("bs4", "beautifulsoup4", "base", True),
        ("fastapi", "fastapi", "base", True),
        ("uvicorn", "uvicorn", "base", True),
        ("huggingface_hub", "huggingface_hub", "base", True),
        ("transformers", "transformers", "train", False),
        ("peft", "peft", "train", False),
        ("accelerate", "accelerate", "train", False),
        ("sentence_transformers", "sentence-transformers", "embeddings", False),
    ]
    for module_name, pip_name, group, required in packages:
        version = _pkg_version(module_name)
        if version:
            add("Python", pip_name, "ok", f"{version} ({group})")
        else:
            hint = "pip install -r requirements/base.txt"
            if group == "train":
                hint = "bash scripts/01_bootstrap.sh --xpu (ou --cpu) — instala torch + transformers + peft + accelerate"
            elif group == "embeddings":
                hint = "pip install -r requirements/embeddings.txt (ou use EMBEDDING_BACKEND=hashing)"
            add("Python", pip_name, "warn", "não instalado", hint)

    # ---------------- llama.cpp ----------------
    llama_root = cfg.root / "third_party" / "llama.cpp"
    binaries = {
        "llama-server": llama_root / "build" / "bin" / "llama-server",
        "llama-quantize": llama_root / "build" / "bin" / "llama-quantize",
        "convert_hf_to_gguf.py": llama_root / "convert_hf_to_gguf.py",
    }
    missing_llama = [name for name, path in binaries.items() if not path.exists()]
    if not missing_llama:
        add("llama.cpp", "Build Vulkan", "ok", f"encontrado em {llama_root}")
    elif shutil.which("llama-server"):
        add(
            "llama.cpp",
            "llama-server do sistema",
            "ok",
            f"usando {shutil.which('llama-server')} (o export-gguf ainda precisa de third_party/llama.cpp)",
        )
    else:
        add(
            "llama.cpp",
            "Build local",
            "warn",
            f"faltando: {', '.join(missing_llama)} em {llama_root}",
            "Rode: bash scripts/20_build_llama_cpp.sh (compila com backend Vulkan).",
        )

    # ---------------- Modelos ----------------
    base_dir = cfg.cfg_path("models.base_model_dir")
    base_ok = (base_dir / "config.json").exists() and any(base_dir.glob("*.safetensors"))
    add("Modelos", "Modelo base (HF)", "ok" if base_ok else "warn", str(base_dir), None if base_ok else "llm-lab download --base")
    gguf = cfg.cfg_path("models.baseline_gguf_path")
    add("Modelos", "GGUF baseline", "ok" if gguf.exists() and gguf.stat().st_size > 0 else "warn", str(gguf), None if gguf.exists() else "llm-lab download --gguf")
    emb_dir = cfg.cfg_path("embeddings.model_dir")
    emb_ok = emb_dir.exists() and any(emb_dir.glob("*.safetensors"))
    add("Modelos", "Embeddings E5", "ok" if emb_ok else "info", str(emb_dir), None if emb_ok else "llm-lab download --embedding (ou use EMBEDDING_BACKEND=hashing)")

    # ---------------- Dados e artefatos ----------------
    processed = cfg.cfg_path("paths.processed_dir")
    corpus = processed / "corpus.jsonl"
    chunks = processed / "chunks" / "all.jsonl"
    index_dir = cfg.cfg_path("paths.index_dir")
    has_index = (index_dir / "meta.json").exists() and (index_dir / "embeddings.npy").exists()
    add("Dados", "Corpus ingerido", "ok" if corpus.exists() else "info", str(corpus), None if corpus.exists() else "Coloque documentos em data/raw/{pdf,epub,txt} e rode: llm-lab ingest")
    add("Dados", "Chunks/splits", "ok" if chunks.exists() else "info", str(chunks), None if chunks.exists() else "llm-lab prepare")
    add("Dados", "Índice vetorial", "ok" if has_index else "info", str(index_dir), None if has_index else "llm-lab index")
    reports_dir = cfg.cfg_path("paths.reports_dir")
    reports = sorted(reports_dir.glob("benchmark_*.json")) if reports_dir.exists() else []
    add("Dados", "Relatórios de benchmark", "info", f"{len(reports)} relatório(s) em {reports_dir}")

    # ---------------- LLM ----------------
    from .llm import make_llm_client

    try:
        client = make_llm_client(cfg)
        health = client.health()
        reachable = bool(health.get("reachable"))
        if client.backend == "mock":
            add("LLM", "Backend", "ok", "mock (extrativo, apenas para testar o encanamento)")
        else:
            add(
                "LLM",
                "Servidor local",
                "ok" if reachable else "info",
                f"{health.get('base_url')} {'acessível' if reachable else 'não está rodando'} "
                f"(modelo esperado: {health.get('model')})",
                None if reachable else "Inicie em outro terminal: make serve-baseline (ou make serve-final).",
            )
    except Exception as exc:
        add("LLM", "Configuração", "warn", f"não foi possível verificar: {exc}")

    counts: dict[str, int] = {}
    for item in checks:
        counts[item["status"]] = counts.get(item["status"], 0) + 1
    return {
        "checked_at": now_iso(),
        "root": str(cfg.root),
        "ok": counts.get("fail", 0) == 0,
        "counts": counts,
        "checks": checks,
    }


def print_doctor(report: dict[str, Any]) -> None:
    """Imprime o relatório agrupado por seção."""
    current = None
    for item in report["checks"]:
        if item["section"] != current:
            current = item["section"]
            print(f"\n== {current} ==")
        label = STATUS_LABEL.get(item["status"], f"[{item['status']}]")
        print(f"{label} {item['name']}: {item['detail']}")
        if item.get("hint"):
            print(f"        → {item['hint']}")
    counts = report.get("counts", {})
    print(
        "\nResumo: "
        + ", ".join(f"{key}={counts.get(key, 0)}" for key in ("ok", "warn", "info", "fail"))
    )
    if counts.get("fail"):
        print("Há erros bloqueantes. Corrija os itens [erro] antes de continuar.")
    elif counts.get("warn"):
        print("Há avisos. Se o hardware alvo ainda não está configurado, siga as dicas acima.")
    else:
        print("Ambiente pronto para o laboratório.")
