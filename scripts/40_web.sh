#!/usr/bin/env bash
# Sobe a interface Web local (FastAPI + UI estática). Requer índice construído e LLM rodando.
# Uso: bash scripts/40_web.sh [--host 127.0.0.1] [--port 8000]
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

exec "${LAB[@]}" web "$@"
