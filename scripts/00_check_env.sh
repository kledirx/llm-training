#!/usr/bin/env bash
# Diagnóstico somente leitura do ambiente alvo (Debian + Intel Arc A750).
# Uso: bash scripts/00_check_env.sh
set -u

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

section() {
  echo
  echo "======================================================================"
  echo " $1"
  echo "======================================================================"
}

section "Sistema"
if [ -r /etc/os-release ]; then
  # shellcheck disable=SC1091
  . /etc/os-release
  echo "Distribuição : ${PRETTY_NAME:-desconhecida}"
else
  echo "Distribuição : $(uname -s)"
fi
echo "Kernel       : $(uname -r)"
echo "Arquitetura  : $(uname -m)"
echo "Usuário      : $(id -un) (grupos: $(id -nG))"

section "CPU e memória"
if command -v lscpu >/dev/null 2>&1; then
  lscpu | grep -E "^(Model name|Arquitetura|Architecture|CPU\(s\)|Thread|Core|Socket|CPU max MHz)" || lscpu | head -20
else
  echo "lscpu não instalado (sudo apt install util-linux)"
fi
echo
free -h 2>/dev/null || true

section "Disco"
df -h "$ROOT" 2>/dev/null || df -h .

section "GPUs e drivers"
if command -v lspci >/dev/null 2>&1; then
  echo "-- Placas de vídeo/3D --"
  lspci | grep -Ei "vga|3d|display" || echo "Nenhuma GPU listada pelo lspci."
else
  echo "lspci não instalado (sudo apt install pciutils)"
fi
echo
echo "-- Dispositivos /dev/dri --"
ls -l /dev/dri 2>/dev/null || echo "/dev/dri não existe (driver de GPU não carregado?)"
echo
echo "-- Módulos do kernel relacionados --"
if command -v lsmod >/dev/null 2>&1; then
  lsmod | grep -Ei "i915|xe|amdgpu|nvidia" || echo "Nenhum módulo de GPU conhecido carregado."
fi
echo
for tool in xpu-smi sycl-ls vulkaninfo clinfo; do
  if command -v "$tool" >/dev/null 2>&1; then
    echo "-- $tool disponível: $(command -v "$tool") --"
    if [ "$tool" = "vulkaninfo" ]; then
      vulkaninfo --summary 2>/dev/null | grep -E "deviceName|driverName|apiVersion" | head -12 || true
    fi
  else
    echo "-- $tool: não encontrado (opcional) --"
  fi
done

section "Pacotes do sistema relevantes"
if command -v dpkg >/dev/null 2>&1; then
  for pkg in python3 python3-venv python3-pip build-essential cmake git \
             libvulkan1 libvulkan-dev mesa-vulkan-drivers vulkan-tools \
             intel-level-zero-gpu intel-opencl-icd intel-media-va-driver; do
    if dpkg -s "$pkg" >/dev/null 2>&1; then
      echo "  [ok]     $pkg ($(dpkg-query -W -f='${Version}' "$pkg" 2>/dev/null))"
    else
      echo "  [ausente] $pkg"
    fi
  done
else
  echo "dpkg não encontrado (sistema não-Debian?)"
fi

section "Python e ferramentas de build"
for py in python3.11 python3.12 python3.13 python3; do
  if command -v "$py" >/dev/null 2>&1; then
    echo "  $py -> $("$py" --version 2>&1) ($(command -v "$py"))"
  fi
done
if command -v cmake >/dev/null 2>&1; then
  echo "  cmake -> $(cmake --version | head -1) (llama.cpp atual exige >= 3.22.1)"
else
  echo "  cmake -> NÃO ENCONTRADO"
fi
command -v git >/dev/null 2>&1 && echo "  git -> $(git --version)" || echo "  git -> NÃO ENCONTRADO"
command -v g++ >/dev/null 2>&1 && echo "  g++ -> $(g++ --version | head -1)" || echo "  g++ -> NÃO ENCONTRADO"

if [ -x "$ROOT/.venv/bin/python" ]; then
  section "venv do laboratório"
  "$ROOT/.venv/bin/python" --version
  if [ -x "$ROOT/.venv/bin/llm-lab" ]; then
    "$ROOT/.venv/bin/llm-lab" doctor || true
  else
    echo "Pacote llm-lab ainda não instalado no venv. Rode: bash scripts/01_bootstrap.sh"
  fi
else
  echo
  echo "Ainda não existe .venv/ em $ROOT."
  echo "Próximo passo: bash scripts/01_bootstrap.sh --xpu   (ou --cpu / --auto / --minimal)"
fi

echo
echo "Diagnóstico concluído. Nada foi alterado."
