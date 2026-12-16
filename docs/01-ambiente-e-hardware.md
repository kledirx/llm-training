# 01 — Ambiente, hardware e modelos

Esta etapa prepara o terreno: confere o Debian e o Intel Arc A750, instala as dependências
no `.venv`, baixa os modelos uma única vez e compila o `llama.cpp` com Vulkan.

## Como fazer

### 1. Diagnóstico somente leitura

```bash
bash scripts/00_check_env.sh      # ou: make check-env
```

O script mostra distribuição, kernel, CPU, memória, disco, GPUs (`lspci`, `/dev/dri`,
módulos `i915`/`xe`), ferramentas (`xpu-smi`, `sycl-ls`, `vulkaninfo`, `clinfo`), pacotes
Debian relevantes, versões de Python/CMake/git/g++ e, se existir, roda `llm-lab doctor`.

### 2. Pacotes de sistema (Debian)

```bash
sudo apt update
sudo apt install -y python3.11 python3.11-venv python3-venv build-essential cmake git \
  libvulkan1 libvulkan-dev mesa-vulkan-drivers vulkan-tools pciutils util-linux
```

- **Python 3.11** é o recomendado (há wheels PyTorch XPU para 3.11–3.13; o bootstrap tenta
  `python3.11`, depois `3.12`, `3.13`, `python3` e avisa se encontrar 3.14).
- **CMake ≥ 3.22.1** e **Python 3** são exigidos pelo build atual do `llama.cpp` (ele
  compila o Shaderc do fonte para o backend Vulkan).
- Para o PyTorch XPU enxergar a Arc, instale o driver Intel compute (Level Zero/OpenCL)
  conforme a sua distribuição e garanta que seu usuário esteja em `render` e `video`:
  `sudo usermod -aG render,video "$USER"` (depois faça logout/login).

### 3. Bootstrap do `.venv`

```bash
bash scripts/01_bootstrap.sh --auto      # ou: make bootstrap
# bash scripts/01_bootstrap.sh --xpu     # ou: make bootstrap-xpu   (força PyTorch XPU)
# bash scripts/01_bootstrap.sh --cpu     # ou: make bootstrap-cpu   (força PyTorch CPU)
# bash scripts/01_bootstrap.sh --minimal # ou: make bootstrap-minimal (só base, sem torch)
source .venv/bin/activate
```

O que o bootstrap faz:

1. Escolhe o interpretador (`PYTHON_BIN=python3.11` força um específico) e cria/rea-proveita
   `.venv` (`VENV_DIR=.venv` para outro caminho).
2. No modo `--auto`, procura GPU Intel por `lspci`/`xpu-smi`/`sycl-ls`: se encontrar, usa
   PyTorch do índice XPU (`https://download.pytorch.org/whl/xpu`); senão, CPU
   (`https://download.pytorch.org/whl/cpu`).
3. Instala primeiro o `torch` (para não ser trocado pela wheel de CPU do PyPI) e depois
   `requirements/base.txt`, `requirements/embeddings.txt` e `requirements/train.txt`.
4. Instala o pacote `llm-lab` em modo editável (`pip install -e . --no-deps`).
5. Mostra a versão do `torch` e se `torch.xpu.is_available()` é `True`.

### 4. Diagnóstico completo

```bash
llm-lab doctor          # ou: make doctor
llm-lab doctor --json   # relatório em JSON (útil para abrir issue)
```

Seções verificadas: Sistema, Hardware, Python (PyTorch, `transformers`, `peft`, etc.),
`llama.cpp` (binários), Biblioteca Vulkan, Modelos (base, GGUF, embeddings), Dados
(direitos de leitura/escrita, contagem em `data/raw`), LLM (alcance do servidor). Códigos:
`ok`, `warn`, `info`, `fail`; o comando retorna 0 se não houver `fail`.

### 5. Download dos modelos (uma única vez)

```bash
llm-lab download            # ou: make download — baixa os três (≈5,5 GB)
llm-lab download --base     # só o modelo base HF (~4 GB)
llm-lab download --gguf     # só o GGUF baseline Q4_K_M (~1 GB)
llm-lab download --embedding # só o modelo de embeddings (~0,5 GB)
llm-lab download --force    # baixa novamente
```

Destinos (configuráveis em `configs/lab.yaml`):

- `artifacts/models/base/qwen2.5-1.5b-instruct/`
- `artifacts/models/baseline/qwen2.5-1.5b-instruct-q4_k_m.gguf`
- `artifacts/models/embeddings/multilingual-e5-small/`
- registro em `artifacts/models/downloads.json`

Depois desta etapa, nenhum comando do laboratório precisa de internet.

### 6. Compilar o `llama.cpp` com Vulkan

```bash
bash scripts/20_build_llama_cpp.sh          # ou: make build-llama (Vulkan, Arc A750)
bash scripts/20_build_llama_cpp.sh --cpu    # sem Vulkan, para depuração
```

Variáveis úteis: `LLAMA_CPP_DIR` (padrão `third_party/llama.cpp`), `LLAMA_CPP_REF`
(tag/commit opcional), `LLAMA_JOBS` (paralelismo). O script verifica `git`, `cmake`,
compilador C++, `python3`, versão do CMake e headers Vulkan, clona (raso) o repositório,
configura com `-DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release` e compila. Ao final confere se
existem `build/bin/llama-server`, `llama-quantize` e `llama-cli`.

## Por que fazer

- O laboratório precisa de dois mundos que usam a mesma GPU de formas diferentes:
  **treino** (PyTorch XPU, tensores em `bf16`) e **inferência** (`llama.cpp` Vulkan, GGUF
  quantizado). Separar o ambiente em `.venv` evita conflitos com o Python do sistema.
- Baixar os modelos manualmente e registrá-los em disco permite que todo o restante rode
  offline e de forma reproduzível.
- O diagnóstico antes de instalar economiza tempo: a maioria dos problemas no Arc é de
  driver/grupo/permissão ou de CMake antigo, não do código do laboratório.

## O que você vai aprender

- Como um projeto Python isola dependências e por que a ordem `torch` → requisitos importa
  quando se usa um índice alternativo (`--index-url`).
- Como verificar se o backend XPU do PyTorch está ativo e como o Vulkan enxerga a GPU
  (`vulkaninfo --summary`, `llama-server --list-devices`).
- O que é um GGUF quantizado e por que usamos `Q4_K_M` (~1 GB) para inferência e
  `safetensors` em `bf16`/`fp32` para treino.
- Por que não usamos IPEX-LLM (arquivado em 28/01/2026, problemas de segurança conhecidos)
  e nem QLoRA (o modelo de 1,5B com LoRA cabe na VRAM de 8 GB).

## Resolução de problemas

- **`torch.xpu.is_available()` é `False`** — verifique o driver Intel compute, grupos
  `render`/`video`, reinicie a sessão e rode `llm-lab doctor`. Se estiver em outra máquina
  (sem Arc), use `--cpu` no bootstrap e `TRAIN_DEVICE=cpu`.
- **Erro de wheel XPU no pip** — provavelmente Python 3.14 ou sem wheel para sua versão.
  Use Python 3.11: `sudo apt install python3.11 python3.11-venv` e
  `PYTHON_BIN=python3.11 bash scripts/01_bootstrap.sh --xpu`.
- **CMake antigo** — o `llama.cpp` atual exige ≥ 3.22.1. Atualize pelo repositório da
  distribuição ou instale um CMake novo (ex.: `pip install --user cmake`).
- **`/usr/include/vulkan/vulkan.h` não encontrado** — `sudo apt install libvulkan-dev
  libvulkan1 mesa-vulkan-drivers vulkan-tools`. Para depurar sem Vulkan:
  `bash scripts/20_build_llama_cpp.sh --cpu` e depois rode o servidor com `LLM_NGL=0`.
- **Compilação do Shaderc demora** — é esperado na primeira vez; use `LLAMA_JOBS=$(nproc)`
  ou um número menor se faltar RAM. O binário fica em cache nas próximas execuções.
- **Download interrompido** — rode de novo (os arquivos já baixados são reaproveitados) ou
  `llm-lab download --force` para refazer uma parte.
- **Repositório com acesso restrito** — defina `HF_TOKEN` no `.env` antes de baixar.
- **Disco cheio** — reserve ~15–20 GB livres (modelos, merge em `float32` ~6 GB, GGUF
  intermediário, `third_party/llama.cpp`).
