# Laboratório de Modelo Local

Guia prático, passo a passo, para construir **do zero e 100% local** um assistente de
perguntas e respostas baseado **exclusivamente nos seus documentos** (PDF, EPUB e TXT):
ingestão → índice vetorial → RAG com citações e recusa → geração de dados → treino LoRA
de domínio → fine-tuning SFT → exportação GGUF → benchmark baseline × final → interface
Web de conversa.

Foi desenhado para aprendizado e para o hardware alvo:

- **CPU**: Intel Core i5
- **RAM**: 32 GB
- **GPU**: Intel Arc A750 (8 GB, Vulkan para inferência e PyTorch XPU para treino)
- **Sistema**: Debian Linux

> **Importante sobre o hardware alvo**: o código e os comandos foram construídos e testados
> neste repositório com backend `mock`/embeddings `hashing` (sem GPU) e com um treino real
> curto em CPU usando `Qwen/Qwen2.5-0.5B-Instruct`. O caminho Intel Arc A750
> (PyTorch XPU, backend Vulkan do `llama.cpp` e treino do `Qwen2.5-1.5B-Instruct` no
> hardware alvo) **não foi executado neste ambiente de desenvolvimento** — trate os
> comandos `--xpu` e Vulkan como instruções para a sua máquina, com os problemas comuns
> documentados em [`docs/09-solucao-de-problemas.md`](docs/09-solucao-de-problemas.md).

## Aviso de escopo: o que “exclusivamente dos seus documentos” significa

- O sistema **recusa responder** quando o conteúdo não está nos trechos recuperados dos seus
  documentos (`min_score`, prompt rígido, citações `[S#]` e resposta padrão de recusa).
- Ainda assim, o modelo base `Qwen/Qwen2.5-1.5B-Instruct` foi **pré-treinado** em dados
  públicos da internet. O ajuste fino (LoRA) **não apaga** todo o conhecimento paramétrico
  do modelo base; ele especializa estilo, formato de resposta, uso de citações e vocabulário
  do seu domínio. Treinar um LLM do zero apenas com seus documentos é inviável em 8 GB de
  VRAM e em um i5.
- Por isso o laboratório combina **RAG restrito ao corpus + prompts rígidos + citações +
  recusa + benchmark** (incluindo perguntas sem resposta no corpus e verificação de citação
  da fonte correta). Os relatórios mostram, com números, o quanto o sistema respeita essa
  restrição.
- **Não foi usado IPEX-LLM**: o projeto foi arquivado em 28/01/2026 e possui problemas de
  segurança conhecidos. O laboratório usa **PyTorch XPU nativo** para treino e
  **`llama.cpp` com backend Vulkan** para inferência.

## Visão geral das camadas

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│ CAMADA 8 — Interface Web local (app/web + FastAPI, 127.0.0.1:8000)          │
│   conversa com histórico, status de índice/LLM, citações [S#] clicáveis     │
├──────────────────────────────────────────────────────────────────────────────┤
│ CAMADA 7 — Benchmark e avaliação (artifacts/reports/benchmark_*.json/.md)   │
│   Pass Rate, Hit@k/MRR, citação correta, recusa, tokens, latência, tokens/s │
├──────────────────────────────────────────────────────────────────────────────┤
│ CAMADA 6 — Fine-tuning SFT + exportação GGUF                                │
│   LoRA nos pares QA (prompt mascarado) → merge → f16 → Q4_K_M               │
├──────────────────────────────────────────────────────────────────────────────┤
│ CAMADA 5 — Treino de domínio (continuação)                                   │
│   LoRA r=16/alpha=32 nos chunks de treino → merge → domain-merged            │
├──────────────────────────────────────────────────────────────────────────────┤
│ CAMADA 4 — Dados de treino/avaliação                                         │
│   QA silver gerado pelo LLM local + QA manual em data/eval/manual_qa.jsonl  │
├──────────────────────────────────────────────────────────────────────────────┤
│ CAMADA 3 — Recuperação (RAG) + índice vetorial                              │
│   chunks → embeddings (E5 small) → índice NumPy → top-k → citações/recusa   │
├──────────────────────────────────────────────────────────────────────────────┤
│ CAMADA 2 — Ingestão e limpeza                                                │
│   PDF (pypdf) / EPUB (EbookLib+BeautifulSoup) / TXT → corpus.jsonl limpo    │
├──────────────────────────────────────────────────────────────────────────────┤
│ CAMADA 1 — Dados brutos e hardware                                           │
│   data/raw/{pdf,epub,txt} + Debian, i5, 32 GB RAM, Arc A750, PyTorch XPU,   │
│   llama.cpp Vulkan, modelos baixados uma única vez (depois roda offline)    │
└──────────────────────────────────────────────────────────────────────────────┘
```

Todo o funcionamento em tempo de execução é **local**: o `llama-server` escuta em
`127.0.0.1:8080`, a Web em `127.0.0.1:8000` e a UI não usa CDN nem serviços externos.
A internet é usada apenas nos passos iniciais de instalação (`apt`, `pip`, download do
modelo base, do GGUF baseline, do modelo de embeddings e clone do `llama.cpp`).

## Modelos e licenças

| Papel | Modelo | Observação |
|---|---|---|
| Base para LoRA/merge | `Qwen/Qwen2.5-1.5B-Instruct` | licença Apache 2.0; ~4 GB em `artifacts/models/base/` |
| GGUF baseline | `Qwen/Qwen2.5-1.5B-Instruct-GGUF` → `qwen2.5-1.5b-instruct-q4_k_m.gguf` | ~1 GB; usado no `llama-server` e no benchmark baseline |
| Embeddings | `intfloat/multilingual-e5-small` | multilíngue, ~0,5 GB; `device: cpu` não disputa a VRAM |

Alternativas sem download para testar o encanamento: `LLM_BACKEND=mock` (respostas
extrativas determinísticas) e `EMBEDDING_BACKEND=hashing` (vetores por hash). Os números
do benchmark em modo mock **não** medem qualidade de um LLM real.

## Requisitos de sistema (Debian, Arc A750)

Pacotes de sistema (exemplo):

```bash
sudo apt update
sudo apt install -y python3.11 python3.11-venv python3-venv build-essential cmake git \
  libvulkan1 libvulkan-dev mesa-vulkan-drivers vulkan-tools pciutils util-linux
```

- O `llama.cpp` atual compila o Shaderc do fonte para o backend Vulkan e exige
  **CMake ≥ 3.22.1**, **Python 3**, `libvulkan-dev` e compilador C++.
- Para treino no Arc, instale o driver Intel compute (Level Zero / OpenCL) conforme a
  documentação da sua distribuição e verifique com `xpu-smi` ou
  `python -c "import torch; print(torch.xpu.is_available())"` depois do bootstrap.
- O caminho padrão do seu usuário nos grupos `render`/`video` costuma ser necessário:
  `sudo usermod -aG render,video "$USER"` e reiniciar a sessão.

## Início rápido

Os mesmos passos existem em `make` e em `scripts/`/`llm-lab`. Use o que preferir.

### 1. Diagnóstico, ambiente e dependências (uma vez)

```bash
bash scripts/00_check_env.sh          # ou: make check-env   (somente leitura)
bash scripts/01_bootstrap.sh --auto   # ou: make bootstrap   (detecta Arc → XPU, senão CPU)
# forçar: --xpu (make bootstrap-xpu) | --cpu (make bootstrap-cpu) | --minimal (make bootstrap-minimal)
source .venv/bin/activate
llm-lab doctor                        # ou: make doctor
```

O bootstrap recomenda **Python 3.11** (há wheels PyTorch XPU para 3.11–3.13). No modo
`--minimal` instala só o básico para testar com `mock`/`hashing`, sem `torch`.

### 2. Modelos e `llama.cpp` (uma vez; requer internet)

```bash
llm-lab download          # ou: make download — base + GGUF baseline + embeddings (~5,5 GB)
bash scripts/20_build_llama_cpp.sh    # ou: make build-llama (Vulkan; use --cpu para depurar)
```

### 3. Seus documentos e o índice vetorial

```bash
# copie seus arquivos para data/raw/pdf, data/raw/epub e data/raw/txt
llm-lab ingest     # extrai, limpa, deduplica → data/processed/corpus.jsonl
llm-lab prepare    # chunks + split treino/validação/teste por documento
llm-lab index      # embeddings locais + índice vetorial em artifacts/index/
```

### 4. Servidor baseline, dados de QA e benchmark baseline

Em um terminal (deixe rodando):

```bash
bash scripts/30_serve_baseline.sh     # ou: make serve-baseline   (llama-server Vulkan em :8080)
```

Em outro terminal, com o venv ativado:

```bash
llm-lab generate-qa                                    # QA silver (LLM local) + exemplos SFT
llm-lab manual-qa-template                             # imprima o modelo de QA manual
llm-lab manual-qa-template --output data/eval/manual_qa.jsonl
# edite data/eval/manual_qa.jsonl com perguntas e respostas reais do seu corpus
llm-lab benchmark --tag baseline                       # relatórios em artifacts/reports/
```

### 5. Treino LoRA de domínio → SFT → GGUF

```bash
llm-lab train --stage domain            # ou: make train-domain  (continuação nos chunks de treino)
llm-lab merge --stage domain --overwrite  # ou: make merge-domain
llm-lab train --stage sft               # ou: make train-sft     (usa domain-merged se existir)
llm-lab merge --stage sft --overwrite     # ou: make merge-sft
llm-lab export-gguf                     # ou: make export-gguf   (f16 → Q4_K_M)
```

### 6. Benchmark final e interface Web

Pare o servidor baseline (`Ctrl+C`) e suba o modelo final:

```bash
bash scripts/31_serve_final.sh          # ou: make serve-final
```

Em outro terminal:

```bash
llm-lab benchmark --tag final --compare baseline   # ou: make benchmark-final
bash scripts/40_web.sh                             # ou: make web → http://127.0.0.1:8000
```

### Testar tudo sem GPU e sem baixar modelos

```bash
LLM_BACKEND=mock EMBEDDING_BACKEND=hashing bash scripts/01_bootstrap.sh --minimal
source .venv/bin/activate
LLM_BACKEND=mock EMBEDDING_BACKEND=hashing llm-lab ingest
LLM_BACKEND=mock EMBEDDING_BACKEND=hashing llm-lab prepare
LLM_BACKEND=mock EMBEDDING_BACKEND=hashing llm-lab index
LLM_BACKEND=mock EMBEDDING_BACKEND=hashing llm-lab generate-qa
LLM_BACKEND=mock EMBEDDING_BACKEND=hashing llm-lab benchmark --tag baseline
LLM_BACKEND=mock EMBEDDING_BACKEND=hashing llm-lab chat -q "Qual o prazo de férias?"
LLM_BACKEND=mock EMBEDDING_BACKEND=hashing make web
```

Ou rode a suíte de testes: `pip install -r requirements/dev.txt` e `make test` (ou
`pytest -q`); com o bootstrap completo as dependências de desenvolvimento podem ser
instaladas depois com `pip install -r requirements/dev.txt`.

## Tabela de etapas

| # | Etapa | Comando principal | Atalho `make` | Documento |
|---|---|---|---|---|
| 0 | Ambiente, hardware, modelos, `llama.cpp` | `check-env`, `bootstrap`, `doctor`, `download`, `build-llama` | `check-env`, `bootstrap`, `doctor`, `download`, `build-llama` | [`docs/01-ambiente-e-hardware.md`](docs/01-ambiente-e-hardware.md) |
| 1–2 | Ingestão e limpeza de PDF/EPUB/TXT | `llm-lab ingest` | `make ingest` | [`docs/02-dados-e-ingestao.md`](docs/02-dados-e-ingestao.md) |
| 3 | Chunks, split, embeddings, índice | `llm-lab prepare`, `llm-lab index` | `make prepare`, `make index` | [`docs/03-chunks-e-indice-vetorial.md`](docs/03-chunks-e-indice-vetorial.md) |
| 4 | RAG com citações e recusa | `llm-lab chat` | `make chat` | [`docs/04-rag-e-citacoes.md`](docs/04-rag-e-citacoes.md) |
| 5 | QA silver, QA manual e SFT | `llm-lab generate-qa`, `llm-lab manual-qa-template` | `make generate-qa`, `make manual-qa` | [`docs/05-dados-de-treino-e-qa.md`](docs/05-dados-de-treino-e-qa.md) |
| 6 | Treino LoRA de domínio e SFT, merge, GGUF | `llm-lab train`, `llm-lab merge`, `llm-lab export-gguf` | `train-domain`, `merge-domain`, `train-sft`, `merge-sft`, `export-gguf` | [`docs/06-treino-lora-e-finetuning.md`](docs/06-treino-lora-e-finetuning.md) |
| 7 | Benchmark baseline × final | `llm-lab benchmark --tag baseline` / `--tag final --compare baseline` | `benchmark-baseline`, `benchmark-final` | [`docs/07-benchmark.md`](docs/07-benchmark.md) |
| 8 | Interface Web local | `llm-lab web` | `make web` | [`docs/08-interface-web.md`](docs/08-interface-web.md) |
| — | Problemas comuns | — | — | [`docs/09-solucao-de-problemas.md`](docs/09-solucao-de-problemas.md) |

Cada documento de etapa segue o mesmo formato: **Como fazer**, **Por que fazer**, **O que
você vai aprender** e **Resolução de problemas**.

## Estrutura do projeto

```text
Model-Training/
├── README.md                  ← este guia
├── Makefile                   ← atalhos para cada etapa
├── .env.example               ← variáveis de ambiente opcionais (copie para .env)
├── configs/lab.yaml           ← configuração central de todas as etapas
├── docs/                      ← 00-mapa-do-laboratorio.md … 09-solucao-de-problemas.md
├── prompts/                   ← prompts versionados (RAG, geração de QA, juiz)
├── app/web/                   ← interface estática (HTML/CSS/JS sem CDN)
├── scripts/                   ← 00_check_env.sh, 01_bootstrap.sh, 02_download_models.sh,
│                                20_build_llama_cpp.sh, 30/31_serve_*.sh, 40_web.sh
├── src/llm_lab/               ← pacote Python (CLI, ingestão, índice, RAG, treino, benchmark, API)
├── tests/                     ← suíte pytest (mock + hashing; sem rede)
├── data/
│   ├── raw/{pdf,epub,txt}/    ← coloque seus documentos aqui
│   ├── interim/               ← reservado para extrações intermediárias
│   ├── processed/             ← corpus, chunks, splits, QA silver e datasets
│   └── eval/                  ← manual_qa.example.jsonl e seu manual_qa.jsonl
├── artifacts/
│   ├── models/                ← base, GGUF baseline, merged, GGUF final
│   ├── adapters/              ← adaptadores LoRA (domain, sft)
│   ├── index/                 ← índice vetorial (embeddings.npy + meta.json)
│   ├── reports/               ← relatórios de benchmark e exportação
│   └── logs/                  ← logs
├── third_party/llama.cpp/     ← clone/compilação do llama.cpp (ignorado pelo git)
├── requirements/              ← base, embeddings, train, dev
└── pyproject.toml             ← pacote `llm-lab` e entrypoint da CLI
```

## Configuração e privacidade

- Tudo é configurado em [`configs/lab.yaml`](configs/lab.yaml); variáveis de ambiente (ou
  `.env`) sobrescrevem os principais valores — veja [`.env.example`](.env.example).
- Os servidores escutam apenas em `127.0.0.1` por padrão.
- `data/raw/` (exceto READMEs), `data/processed/`, `artifacts/`, `third_party/` e
  `data/eval/manual_qa.jsonl` estão no `.gitignore` para evitar vazar documentos privados.
- O [`.env`](.env.example) também é ignorado pelo git.

## O que foi validado neste repositório

- `pytest` completo (mock/hashing, API Web, CLI, scoring do benchmark, dados de treino,
  download com Hub falso): **54 testes passando**.
- Validação real curta de **treino LoRA + merge em CPU** com `Qwen/Qwen2.5-0.5B-Instruct`
  (1 época, dataset mínimo, `max_seq_length` reduzido): os detalhes e números ficam em
  [`docs/06-treino-lora-e-finetuning.md`](docs/06-treino-lora-e-finetuning.md#validação-real-feita-neste-repositório).
- **Não validado neste ambiente**: PyTorch XPU no Intel Arc A750, compilação/execução do
  `llama.cpp` com Vulkan na Arc, treino completo do `Qwen2.5-1.5B-Instruct` com os
  hiperparâmetros padrão e a exportação GGUF do modelo final. Esses passos dependem do
  hardware alvo e estão documentados com os erros mais prováveis.
