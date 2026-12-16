#!/usr/bin/env bash
# Sobe o llama-server (backend Vulkan) com o GGUF FINAL (após treino + merge + export-gguf).
# Use em um terminal separado enquanto roda benchmark, chat ou web.
#
# Uso: bash scripts/31_serve_final.sh [caminho/do/modelo.gguf]
# Variáveis: LLM_HOST, LLM_PORT, LLM_MODEL (--alias), LLM_CTX, LLM_NGL, LLM_EXTRA_ARGS, MODEL_PATH
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
if [ -f "$ROOT/.env" ]; then
  set -a
  # shellcheck disable=SC1091
  . "$ROOT/.env"
  set +a
fi

MODEL="${1:-${MODEL_PATH:-$ROOT/artifacts/models/lab-sft-q4_k_m.gguf}}"
if [ ! -f "$MODEL" ]; then
  echo "[erro] GGUF final não encontrado em: $MODEL" >&2
  echo "       Exporte o modelo treinado primeiro: llm-lab export-gguf" >&2
  echo "       (ele usa artifacts/models/sft-merged ou artifacts/models/domain-merged)" >&2
  exit 1
fi

if [ -n "${LLAMA_SERVER_BIN:-}" ]; then
  SERVER="$LLAMA_SERVER_BIN"
elif [ -x "$ROOT/third_party/llama.cpp/build/bin/llama-server" ]; then
  SERVER="$ROOT/third_party/llama.cpp/build/bin/llama-server"
elif command -v llama-server >/dev/null 2>&1; then
  SERVER="$(command -v llama-server)"
else
  echo "[erro] llama-server não encontrado." >&2
  echo "       Compile o llama.cpp com Vulkan: bash scripts/20_build_llama_cpp.sh" >&2
  exit 1
fi

HOST="${LLM_HOST:-127.0.0.1}"
PORT="${LLM_PORT:-8080}"
ALIAS="${LLM_MODEL:-local-model}"
CTX="${LLM_CTX:-8192}"
NGL="${LLM_NGL:-99}"
EXTRA_ARGS=()
if [ -n "${LLM_EXTRA_ARGS:-}" ]; then
  # shellcheck disable=SC2206
  EXTRA_ARGS=(${LLM_EXTRA_ARGS})
fi

echo "[llama-server] modelo : $MODEL (FINAL treinado)"
echo "[llama-server] alias   : $ALIAS"
echo "[llama-server] endereço: http://$HOST:$PORT/v1"
if [ "$NGL" = "0" ]; then
  echo "[llama-server] GPU offload: 0 camadas (modo CPU)"
else
  echo "[llama-server] GPU offload: $NGL camadas (Vulkan; se faltar VRAM, tente LLM_NGL=20 ou use LLM_NGL=0)"
fi
echo "[llama-server] Pressione Ctrl+C para encerrar."
echo

exec "$SERVER" \
  -m "$MODEL" \
  --alias "$ALIAS" \
  -c "$CTX" \
  -ngl "$NGL" \
  --host "$HOST" \
  --port "$PORT" \
  --no-mmap \
  --jinja \
  "${EXTRA_ARGS[@]}"
