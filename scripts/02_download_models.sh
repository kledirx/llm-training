#!/usr/bin/env bash
# Baixa os modelos do laboratório (uma única vez; depois tudo roda offline).
# Uso: bash scripts/02_download_models.sh [--base] [--gguf] [--embedding] [--force]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [ -x "$ROOT/.venv/bin/llm-lab" ]; then
  LAB=("$ROOT/.venv/bin/llm-lab")
elif command -v llm-lab >/dev/null 2>&1; then
  LAB=("$(command -v llm-lab)")
else
  echo "[erro] llm-lab não encontrado. Rode primeiro: bash scripts/01_bootstrap.sh --xpu" >&2
  exit 1
fi

if [ "$#" -eq 0 ]; then
  echo "[download] baixando modelo base, GGUF baseline e embeddings..."
  echo "[download] tamanho aproximado: ~4 GB (base) + ~1 GB (GGUF Q4_K_M) + ~0,5 GB (embeddings)."
  echo "[download] requer internet apenas neste momento."
fi

exec "${LAB[@]}" download "$@"
