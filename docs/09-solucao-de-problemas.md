# 09 — Solução de problemas

Guia rápido por sintoma. Cada documento de etapa tem uma seção de problemas específica;
aqui ficam os erros mais comuns de todas as camadas.

## Como diagnosticar

```bash
llm-lab doctor              # ambiente, hardware, Python, llama.cpp, Vulkan, modelos, dados, LLM
llm-lab doctor --json       # mesmo relatório em JSON
llm-lab status              # em que etapa o laboratório está e o que falta
LAB_DEBUG=1 llm-lab <cmd>   # mostra traceback completo em caso de erro inesperado
```

- Erros de configuração retornam código **2** com mensagem explicativa.
- Erros de execução retornam código **1** com `[erro] ...` e o próximo passo sugerido.
- A maioria dos comandos imprime `Próximo passo: ...` quando termina bem.

## Problemas por sintoma

| Sintoma | Causa provável | O que fazer |
|---|---|---|
| `torch.xpu.is_available()` retorna `False` | driver Intel compute ausente, usuário fora de `render`/`video`, sessão não reiniciada | instale o driver Level Zero/OpenCL da sua distro, `sudo usermod -aG render,video $USER`, faça logout/login, rode `llm-lab doctor`. Alternativa imediata: `TRAIN_DEVICE=cpu` |
| `não foi possível instalar o PyTorch XPU para Python 3.14` | sem wheel XPU para 3.14 | use Python 3.11: `sudo apt install python3.11 python3.11-venv` e `PYTHON_BIN=python3.11 bash scripts/01_bootstrap.sh --xpu` |
| `CMake X é antigo; llama.cpp atual exige >= 3.22.1` | CMake antigo | atualize o CMake (distro ou `pip install --user cmake`) |
| `headers do Vulkan não encontrados` | falta `libvulkan-dev` | `sudo apt install libvulkan-dev libvulkan1 mesa-vulkan-drivers vulkan-tools` ou compile com `--cpu` |
| `llama-server` não encontra GPU / cai para CPU | Vulkan sem dispositivo ou driver | `vulkaninfo --summary`; verifique `LLM_NGL=99`; teste `LLM_NGL=0` (CPU); veja os dispositivos com `llama-server --list-devices` |
| `O servidor LLM não está acessível em http://127.0.0.1:8080/v1` | `llama-server` desligado ou outra porta | suba `make serve-baseline`/`make serve-final`; alinhe `LLM_BASE_URL`/`llm.base_url`; ou use `LLM_BACKEND=mock` |
| HTTP 400/404 no `/chat/completions` | `llm.model` diferente do `--alias` do servidor | use o mesmo valor em `LLM_MODEL`/`llm.model` e no script do servidor |
| Tempo esgotado ao chamar o LLM | modelo lento/CPU/contexto longo | aumente `LLM_TIMEOUT_S`, reduza `LLM_MAX_TOKENS`, `llm.max_context_chars`, `TOP_K` |
| `Nenhum documento foi ingerido` | pasta errada, formatos não suportados, PDF só imagem | veja `data/processed/ingest_manifest.json`; use OCR (`ocrmypdf`) em PDFs digitalizados |
| `PDF sem texto extraível` | PDF escaneado (imagem) | aplique OCR antes de ingerir |
| `manual_qa.jsonl` ignorado / itens faltando | JSON inválido, `question` com menos de 5 caracteres, `answer` vazio sem `unanswerable: true` | veja os avisos impressos pelo benchmark e corrija o JSONL |
| `Índice não encontrado` (HTTP 409, `IndexNotFoundError`) | falta `ingest`/`prepare`/`index` | rode `llm-lab ingest && llm-lab prepare && llm-lab index` |
| Aviso “Os chunks mudaram depois do índice” | `prepare` rodou depois de `index` | rode `llm-lab index` |
| `EmbedderError` / tentativa de baixar embeddings | modelo E5 não baixado ou `sentence-transformers` ausente | `llm-lab download --embedding` e bootstrap sem `--minimal`; sem rede, `EMBEDDING_BACKEND=hashing` |
| `Sem split de validação (poucos documentos)` | menos de 5 documentos | normal com poucos arquivos; adicione mais documentos para um split realista |
| `leakage_risk: true` | apenas 1 documento | adicione mais documentos; com 1 documento o teste usa chunks do mesmo documento |
| `Dataset não encontrado` no treino de domínio | falta `prepare` | `llm-lab prepare` |
| `Dataset não encontrado` no treino SFT | falta `generate-qa` ou nenhum par | suba o LLM, rode `llm-lab generate-qa` e confira `qa/summary.json` |
| `Dependências de treino ausentes` | bootstrap mínimo ou sem torch | `bash scripts/01_bootstrap.sh --xpu` (ou `--cpu`) |
| `O diretório de saída já existe e não está vazio` | treino/merge anterior | `--overwrite` ou outro `--output` |
| OOM no treino (VRAM) | `max_seq_length`/batch grandes ou `llama-server` junto | reduza `--max-seq-length` (ex.: 768), mantenha gradient checkpointing, feche o servidor; em último caso `TRAIN_DEVICE=cpu` |
| OOM no merge (RAM) | merge em `float32` (~7 GB para 1,5B) | feche outros programas; com 32 GB de RAM é folgado |
| `Adaptador não encontrado` | merge antes do treino ou caminho errado | treine a etapa ou passe `--adapter` correto |
| Erro no merge “adaptador treinado sobre outro modelo” | base trocada entre treino e merge | refaça o treino com o mesmo base; o SFT usa `domain-merged` automaticamente se existir |
| Erro de atenção (`sdpa`) no XPU | incompatibilidade do backend | `training.attn_implementation: eager` em `configs/lab.yaml` |
| `llama.cpp não encontrado` no `export-gguf` | não compilou | `bash scripts/20_build_llama_cpp.sh` |
| Benchmark final pior que o baseline | overfitting, dados silver ruins, LR/épocas altos | revise QA manual, reduza épocas/LR, teste SFT direto do base (sem domínio), recalibre `min_score` |
| `Nenhum item de avaliação disponível` | sem QA manual e sem `test_pairs.jsonl` | rode `generate-qa` e/ou crie `data/eval/manual_qa.jsonl` |
| `Relatório de comparação não encontrado` | `--compare baseline` antes de rodar baseline ou tag errada | rode `--tag baseline` primeiro; use a mesma tag em `--compare` |
| Sempre recusa | `min_score` alto demais ou prompt restritivo | reduza `MIN_SCORE`/`retrieval.min_score`, teste `0.0`, veja `false_refusal_rate` |
| Responde coisas fora do corpus | `min_score` baixo, modelo ignora prompt | suba `min_score` (E5: 0,70–0,82), reforce prompt, treine SFT com exemplos de recusa |
| Porta 8000 ou 8080 em uso | outro processo/servidor | `--port 8001` / `WEB_PORT`; `LLM_PORT=8081` + `LLM_BASE_URL` correspondente |
| Página da Web sem estilo/JS | `app/web` ausente na raiz usada | rode da raiz do projeto ou garanta `app/web` sob `--root`/`LAB_ROOT` |

## Variáveis de ambiente e precedência

`configs/lab.yaml` é a base; `.env` (na raiz) e variáveis de ambiente sobrescrevem. Ordem:
**YAML < `.env` < ambiente**. Variáveis de ambiente suportadas (veja `ENV_OVERRIDES` em
`src/llm_lab/config.py` e `.env.example`): `LLM_BACKEND`, `LLM_BASE_URL`, `LLM_MODEL`,
`LLM_API_KEY`, `LLM_TEMPERATURE`, `LLM_MAX_TOKENS`, `LLM_TIMEOUT_S`, `EMBEDDING_BACKEND`,
`EMBEDDING_MODEL_ID`, `EMBEDDING_MODEL_DIR`, `EMBEDDING_DEVICE`, `TOP_K`, `MIN_SCORE`,
`TRAIN_BACKEND`, `TRAIN_DEVICE`, `WEB_HOST`, `WEB_PORT`. Para os demais campos (ex.:
`llm.max_context_chars`, `training.precision`, `training.lora`, `benchmark.judge`), edite
`configs/lab.yaml`. Também são reconhecidas `LLM_LAB_CONFIG`, `LAB_ROOT` e `LAB_DEBUG`.

## Recomeçar do zero (com cuidado)

```bash
# só dados derivados e modelos treinados (mantém documentos e modelos baixados):
rm -rf data/processed data/interim artifacts/index artifacts/adapters \
       artifacts/models/domain-merged artifacts/models/sft-merged \
       artifacts/models/lab-sft-q4_k_m.gguf artifacts/reports
# depois: ingest → prepare → index → generate-qa → ...

# teste do encanamento sem GPU/rede:
LLM_BACKEND=mock EMBEDDING_BACKEND=hashing <comando>
```

## Onde ver os detalhes

- Relatório de ingestão: `data/processed/ingest_manifest.json`
- Splits e avisos: `data/processed/chunks/split_manifest.json`
- Índice: `artifacts/index/meta.json`
- Geração de QA: `data/processed/qa/summary.json`
- Treino: `artifacts/adapters/<etapa>/training_summary.json`
- Merge/exportação: `artifacts/models/<merged>/merge_info.json`,
  `artifacts/reports/export_info.json`
- Benchmark: `artifacts/reports/benchmark_<tag>.json` (itens, motivos de falha, avisos)
- Downloads: `artifacts/models/downloads.json`
