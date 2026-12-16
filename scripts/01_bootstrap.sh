#!/usr/bin/env bash
# Cria o ambiente virtual .venv e instala as dependências do laboratório.
#
# Uso:
#   bash scripts/01_bootstrap.sh --auto     # detecta XPU (Intel Arc) ou CPU
#   bash scripts/01_bootstrap.sh --xpu      # força PyTorch XPU (Intel Arc A750)
#   bash scripts/01_bootstrap.sh --cpu      # força PyTorch CPU
#   bash scripts/01_bootstrap.sh --minimal  # só o básico (mock/hashing, sem torch)
#
# Variáveis: PYTHON_BIN=python3.11 (força o interpretador), VENV_DIR=.venv
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

MODE="auto"
for arg in "$@"; do
  case "$arg" in
    --xpu|--cpu|--auto|--minimal) MODE="${arg#--}" ;;
    -h|--help)
      sed -n '2,11p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *)
      echo "[erro] opção desconhecida: $arg" >&2
      echo "Use: --auto | --xpu | --cpu | --minimal" >&2
      exit 2
      ;;
  esac
done

VENV_DIR="${VENV_DIR:-$ROOT/.venv}"
if [ -n "${PYTHON_BIN:-}" ]; then
  PY="$PYTHON_BIN"
else
  PY=""
  for candidate in python3.11 python3.12 python3.13 python3; do
    if command -v "$candidate" >/dev/null 2>&1; then
      PY="$candidate"
      break
    fi
  done
fi
if [ -z "$PY" ]; then
  echo "[erro] nenhum Python encontrado. Instale python3 e python3-venv." >&2
  exit 1
fi
PY_VERSION="$("$PY" -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
PY_MAJOR="$("$PY" -c 'import sys; print(sys.version_info[0])')"
PY_MINOR="$("$PY" -c 'import sys; print(sys.version_info[1])')"
if [ "$PY_MAJOR" -ne 3 ] || [ "$PY_MINOR" -lt 11 ]; then
  echo "[erro] $PY é Python $PY_VERSION; o laboratório requer Python >= 3.11." >&2
  exit 1
fi
if [ "$MODE" != "minimal" ] && [ "$PY_MINOR" -gt 13 ]; then
  echo "[aviso] $PY é Python $PY_VERSION. O PyTorch XPU/CPU pode não ter wheel para esta versão." >&2
  echo "        Recomendado: Python 3.11 (Debian 12). Ex.: sudo apt install python3.11 python3.11-venv" >&2
  echo "        Depois: PYTHON_BIN=python3.11 bash scripts/01_bootstrap.sh --$MODE" >&2
fi

if [ "$MODE" = "auto" ]; then
  HAS_INTEL=0
  if command -v lspci >/dev/null 2>&1 && lspci | grep -Ei "vga|3d|display" | grep -qi intel; then
    HAS_INTEL=1
  elif command -v xpu-smi >/dev/null 2>&1 || command -v sycl-ls >/dev/null 2>&1; then
    HAS_INTEL=1
  fi
  if [ "$HAS_INTEL" -eq 1 ]; then
    MODE="xpu"
  else
    MODE="cpu"
  fi
  echo "[bootstrap] modo automático escolheu: $MODE"
fi

echo "[bootstrap] raiz      : $ROOT"
echo "[bootstrap] python    : $PY ($PY_VERSION)"
echo "[bootstrap] venv      : $VENV_DIR"
echo "[bootstrap] modo      : $MODE"

if [ ! -x "$VENV_DIR/bin/python" ]; then
  echo "[bootstrap] criando ambiente virtual..."
  if ! "$PY" -m venv "$VENV_DIR"; then
    echo "[erro] falha ao criar o venv. No Debian instale: sudo apt install python3-venv (ou python3.11-venv)" >&2
    exit 1
  fi
else
  echo "[bootstrap] reaproveitando venv existente."
fi

VPY="$VENV_DIR/bin/python"
PIP=("$VPY" -m pip)
"${PIP[@]}" install --upgrade pip wheel setuptools

if [ "$MODE" != "minimal" ]; then
  # O torch precisa vir ANTES dos demais requisitos para não ser trocado pela wheel de CPU do PyPI.
  if [ "$MODE" = "xpu" ]; then
    echo "[bootstrap] instalando PyTorch XPU (https://download.pytorch.org/whl/xpu)..."
    if ! "${PIP[@]}" install torch --index-url https://download.pytorch.org/whl/xpu; then
      echo "[erro] não foi possível instalar o PyTorch XPU para Python $PY_VERSION." >&2
      echo "        Verifique se há wheel XPU para esta versão de Python (3.11–3.13) e sua conexão." >&2
      echo "        Alternativa para treinar em CPU: bash scripts/01_bootstrap.sh --cpu" >&2
      exit 1
    fi
  else
    echo "[bootstrap] instalando PyTorch CPU (https://download.pytorch.org/whl/cpu)..."
    "${PIP[@]}" install torch --index-url https://download.pytorch.org/whl/cpu
  fi
  echo "[bootstrap] instalando requisitos (base + embeddings + train)..."
  "${PIP[@]}" install -r requirements/base.txt -r requirements/embeddings.txt -r requirements/train.txt
else
  echo "[bootstrap] modo minimal: instalando apenas requisitos básicos (sem torch/embeddings/treino)."
  "${PIP[@]}" install -r requirements/base.txt
fi

echo "[bootstrap] instalando o pacote llm-lab em modo editável..."
"${PIP[@]}" install -e . --no-deps

if [ -x "$VENV_DIR/bin/llm-lab" ]; then
  "$VENV_DIR/bin/llm-lab" --version
fi

if [ "$MODE" != "minimal" ]; then
  echo "[bootstrap] verificando PyTorch:"
  "$VPY" - <<'PY' || true
try:
    import torch
    xpu = bool(hasattr(torch, "xpu") and torch.xpu.is_available())
    print(f"  torch {torch.__version__} | xpu disponível: {xpu} | cuda disponível: {torch.cuda.is_available()}")
    if hasattr(torch, "xpu") and not xpu:
        print("  [aviso] XPU não disponível. Verifique driver Intel (intel-level-zero-gpu/xpu-smi),")
        print("          grupos render/video e reinicie a sessão. Sem XPU, use TRAIN_DEVICE=cpu.")
except Exception as exc:
    print(f"  [erro] falha ao importar torch: {exc}")
PY
fi

cat <<EOF

[bootstrap] Concluído.

Próximos passos:
  1) Ative o ambiente:        source .venv/bin/activate
  2) Diagnóstico completo:    llm-lab doctor
  3) Baixe os modelos:        llm-lab download
  4) Compile o llama.cpp:     bash scripts/20_build_llama_cpp.sh
  5) Coloque documentos em data/raw/{pdf,epub,txt} e rode: llm-lab ingest
EOF
if [ "$MODE" = "minimal" ]; then
  echo "  (modo minimal: para testar sem modelos use LLM_BACKEND=mock EMBEDDING_BACKEND=hashing)"
fi
