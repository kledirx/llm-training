#!/usr/bin/env bash
# Clona e compila o llama.cpp em third_party/llama.cpp com backend Vulkan (Intel Arc A750).
#
# Uso:
#   bash scripts/20_build_llama_cpp.sh            # Vulkan (padrão)
#   bash scripts/20_build_llama_cpp.sh --cpu      # sem Vulkan (CPU, para depuração)
#
# Variáveis:
#   LLAMA_CPP_DIR   diretório do clone (padrão: third_party/llama.cpp)
#   LLAMA_CPP_REF   tag/commit opcional do llama.cpp (padrão: branch atual do repositório)
#   LLAMA_JOBS      número de jobs de compilação (padrão: nproc)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

VULKAN="ON"
for arg in "$@"; do
  case "$arg" in
    --cpu) VULKAN="OFF" ;;
    -h|--help)
      sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *)
      echo "[erro] opção desconhecida: $arg (use --cpu ou --help)" >&2
      exit 2
      ;;
  esac
done

LLAMA_DIR="${LLAMA_CPP_DIR:-$ROOT/third_party/llama.cpp}"
case "$LLAMA_DIR" in
  /*) ;;
  *) LLAMA_DIR="$ROOT/$LLAMA_DIR" ;;
esac
JOBS="${LLAMA_JOBS:-$(nproc 2>/dev/null || echo 4)}"
BUILD_TYPE="Release"

for tool in git cmake; do
  if ! command -v "$tool" >/dev/null 2>&1; then
    echo "[erro] '$tool' não encontrado. No Debian: sudo apt install git cmake build-essential python3" >&2
    exit 1
  fi
done
if ! command -v g++ >/dev/null 2>&1 && ! command -v clang++ >/dev/null 2>&1; then
  echo "[erro] compilador C++ não encontrado. Instale: sudo apt install build-essential" >&2
  exit 1
fi
if ! command -v python3 >/dev/null 2>&1; then
  echo "[erro] python3 é necessário para compilar o Shaderc (usado pelo backend Vulkan)." >&2
  exit 1
fi

# O llama.cpp atual compila o Shaderc do fonte e exige CMake >= 3.22.1.
CMAKE_VER="$(cmake --version | head -1 | grep -oE '[0-9]+\.[0-9]+\.[0-9]+' | head -1 || true)"
if [ -n "$CMAKE_VER" ]; then
  if [ "$(printf '%s\n' "3.22.1" "$CMAKE_VER" | sort -V | head -1)" != "3.22.1" ]; then
    echo "[erro] CMake $CMAKE_VER é antigo; o llama.cpp atual exige CMake >= 3.22.1." >&2
    echo "        Atualize o CMake (ex.: pip install --user cmake ou repositório oficial)." >&2
    exit 1
  fi
fi

if [ "$VULKAN" = "ON" ]; then
  if [ ! -f /usr/include/vulkan/vulkan.h ]; then
    echo "[erro] headers do Vulkan não encontrados (/usr/include/vulkan/vulkan.h)." >&2
    echo "        Instale: sudo apt install libvulkan-dev libvulkan1 mesa-vulkan-drivers vulkan-tools" >&2
    echo "        (Para compilar sem Vulkan: bash scripts/20_build_llama_cpp.sh --cpu)" >&2
    exit 1
  fi
fi

if [ ! -d "$LLAMA_DIR/.git" ]; then
  echo "[build] clonando llama.cpp em $LLAMA_DIR ..."
  mkdir -p "$(dirname "$LLAMA_DIR")"
  git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "$LLAMA_DIR"
else
  echo "[build] reutilizando clone existente em $LLAMA_DIR"
  if [ -n "${LLAMA_CPP_REF:-}" ]; then
    git -C "$LLAMA_DIR" fetch --depth 1 origin "$LLAMA_CPP_REF"
    git -C "$LLAMA_DIR" checkout --detach FETCH_HEAD
  else
    git -C "$LLAMA_DIR" pull --ff-only || echo "[aviso] não foi possível atualizar o llama.cpp; seguindo com a versão local."
  fi
fi

echo "[build] versão do llama.cpp: $(git -C "$LLAMA_DIR" rev-parse --short HEAD 2>/dev/null || echo '?')"
echo "[build] configurando CMake (GGML_VULKAN=$VULKAN, $BUILD_TYPE)..."
cmake -S "$LLAMA_DIR" -B "$LLAMA_DIR/build" \
  -DCMAKE_BUILD_TYPE="$BUILD_TYPE" \
  -DGGML_VULKAN="$VULKAN" \
  -DLLAMA_BUILD_TESTS=OFF

echo "[build] compilando com $JOBS job(s)... (a primeira compilação do Shaderc pode demorar)"
cmake --build "$LLAMA_DIR/build" --config "$BUILD_TYPE" -j "$JOBS"

SERVER_BIN="$LLAMA_DIR/build/bin/llama-server"
QUANT_BIN="$LLAMA_DIR/build/bin/llama-quantize"
CLI_BIN="$LLAMA_DIR/build/bin/llama-cli"
for bin in "$SERVER_BIN" "$QUANT_BIN" "$CLI_BIN"; do
  if [ ! -x "$bin" ]; then
    echo "[erro] binário esperado não encontrado: $bin" >&2
    echo "        Veja a saída da compilação acima. Em builds antigos os binários ficam em build/bin/." >&2
    exit 1
  fi
done

echo
echo "[build] Binários prontos em $LLAMA_DIR/build/bin:"
echo "  - llama-server   : $SERVER_BIN"
echo "  - llama-quantize : $QUANT_BIN"
echo "  - llama-cli      : $CLI_BIN"
if [ "$VULKAN" = "ON" ]; then
  echo
  echo "[build] Dispositivos detectados (se suportado por esta versão):"
  "$SERVER_BIN" --list-devices 2>/dev/null | head -12 || echo "  (use 'vulkaninfo --summary' para conferir a GPU Vulkan)"
fi
cat <<EOF

Próximos passos:
  - Suba o baseline (outro terminal): bash scripts/30_serve_baseline.sh
  - Exporte o modelo final:           llm-lab export-gguf
EOF
