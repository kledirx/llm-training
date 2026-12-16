# AGENTS.md — Contexto Técnico e Decisões de Arquitetura

Este documento resume a arquitetura, as decisões técnicas, os invariantes e as armadilhas conhecidas do projeto **Laboratório de Modelo Local (`llm-lab`)** para orientar agentes de código que trabalharem neste repositório.

---

## 1. Visão Geral do Projeto

Pipeline **100% local** de perguntas e respostas sobre documentos privados (`.pdf`, `.epub`, `.txt`):

1. **Ingestão** (`llm-lab ingest`): extração, limpeza e deduplicação por SHA-256 → `data/processed/corpus.jsonl`.
2. **Preparação** (`llm-lab prepare`): chunking com sobreposição e split `train`/`val`/`test` → `data/processed/chunks/` e `data/processed/train/domain_*.jsonl`.
3. **Índice vetorial** (`llm-lab index`): embeddings locais + matriz NumPy → `artifacts/index/{chunks.jsonl,embeddings.npy,meta.json}`.
4. **RAG** (`llm-lab chat`, `llm-lab web`): recuperação híbrida (densa + BM25) → prompt rígido com citações `[S#]` e abstenção (`NO_ANSWER_TEXT`).
5. **QA e SFT** (`llm-lab generate-qa`): geração de pares *silver* com LLM local + montagem de `sft_{train,val}.jsonl`.
6. **Treino LoRA e Exportação** (`llm-lab train`, `llm-lab merge`, `llm-lab export-gguf`): LoRA de domínio → merge `float32` → LoRA SFT → merge `float32` → GGUF `f16` → `Q4_K_M`.
7. **Benchmark** (`llm-lab benchmark`): métricas determinísticas, juiz LLM opcional, comparação `baseline` × `final` e calibração sugerida de `retrieval.min_score` → `artifacts/reports/`.
8. **Interface Web** (`llm-lab web`): FastAPI + UI estática em `app/web/` com streaming SSE.

---

## 2. Mapa de Arquivos Principais

- **Configuração**: [`configs/lab.yaml`](configs/lab.yaml), [`.env.example`](.env.example), [`src/llm_lab/config.py`](src/llm_lab/config.py) (`load_config`, precedência `YAML < .env < os.environ`).
- **Ingestão e preparação**: [`src/llm_lab/ingest.py`](src/llm_lab/ingest.py), [`src/llm_lab/prepare.py`](src/llm_lab/prepare.py).
- **Embeddings e busca**: [`src/llm_lab/embeddings.py`](src/llm_lab/embeddings.py), [`src/llm_lab/vector_store.py`](src/llm_lab/vector_store.py).
- **LLM e RAG**: [`src/llm_lab/llm.py`](src/llm_lab/llm.py), [`src/llm_lab/rag.py`](src/llm_lab/rag.py), [`src/llm_lab/prompts.py`](src/llm_lab/prompts.py), [`src/llm_lab/constants.py`](src/llm_lab/constants.py), [`prompts/*.md`](prompts/).
- **QA, Treino e GGUF**: [`src/llm_lab/qa.py`](src/llm_lab/qa.py), [`src/llm_lab/training.py`](src/llm_lab/training.py).
- **Avaliação**: [`src/llm_lab/benchmark.py`](src/llm_lab/benchmark.py), [`data/eval/manual_qa.example.jsonl`](data/eval/manual_qa.example.jsonl).
- **API, UI e CLI**: [`src/llm_lab/api.py`](src/llm_lab/api.py), [`app/web/`](app/web/), [`src/llm_lab/cli.py`](src/llm_lab/cli.py), [`src/llm_lab/doctor.py`](src/llm_lab/doctor.py), [`src/llm_lab/download.py`](src/llm_lab/download.py).
- **Automação**: [`Makefile`](Makefile), [`scripts/*.sh`](scripts/), [`requirements/*.txt`](requirements/).
- **Testes**: [`tests/`](tests/) (fixtures isoladas com `mock` + `hashing` em [`tests/conftest.py`](tests/conftest.py)).

---

## 3. Decisões Técnicas e Invariantes do Sistema

### 3.1. Hardware alvo e stack de ML
- **Alvo**: Debian Linux, Intel Core i5, 32 GB RAM, **Intel Arc A750 (8 GB VRAM)**.
- **Sem IPEX-LLM**: o projeto não utiliza IPEX-LLM (arquivado em 28/01/2026 com problemas de segurança conhecidos).
  - **Treino**: **PyTorch XPU nativo** (`https://download.pytorch.org/whl/xpu`) + `transformers` + `peft` + `accelerate` (`bf16` no XPU, `fp32` na CPU).
  - **Inferência/quantização**: **`llama.cpp` compilado com backend Vulkan** (`scripts/20_build_llama_cpp.sh`, `GGML_VULKAN=ON`), exposto via `llama-server` na porta `8080` com API compatível com OpenAI.
- **Modelos padrão**:
  - Base LoRA: `Qwen/Qwen2.5-1.5B-Instruct`
  - Baseline GGUF: `Qwen/Qwen2.5-1.5B-Instruct-GGUF` (`qwen2.5-1.5b-instruct-q4_k_m.gguf`)
  - Embeddings: `intfloat/multilingual-e5-small` rodando em `device: cpu` para não disputar VRAM com o LLM.
- **Estado de validação em hardware**: os fluxos em `mock`/`hashing` e um smoke test curto em CPU (`Qwen/Qwen2.5-0.5B-Instruct`) foram validados; **PyTorch XPU na Arc A750, `llama.cpp` Vulkan, treino completo do 1.5B e `export-gguf` ainda não foram executados em hardware real**.

### 3.2. Privacidade, Segurança e UI Local
- Servidores escutam apenas em `127.0.0.1` (`llama-server` em `:8080`, FastAPI em `:8000`).
- A UI em `app/web/` não usa CDN, frameworks externos nem bibliotecas remotas.
- **Prevenção de XSS**: todo texto vindo do servidor em `app/web/app.js` deve ser inserido com `textContent` / `createTextNode` (e limpeza com `replaceChildren()`), nunca com `innerHTML`.
- **Carregamento de modelos**: usar sempre `trust_remote_code=False` em `SentenceTransformer`, `AutoTokenizer` e `AutoModelForCausalLM`.
- **Dados privados**: `.gitignore` protege `data/raw/*`, `data/processed/`, `artifacts/`, `.env`, `third_party/` e `data/eval/manual_qa.jsonl`.

### 3.3. Ingestão e Split sem Vazamento
- `discover_files` em `ingest.py` ignora symlinks, arquivos/pastas ocultos e arquivos cujo `stem` seja `readme` (case-insensitive).
- `extract_pdf` aplica `strip_repeated_pdf_headers_footers` (por padrão via `ingest.strip_pdf_headers_footers: true`) apenas quando o PDF possui $\ge 3$ páginas não vazias, normalizando números de página para não remover conteúdo legítimo de documentos curtos.
- `prepare_datasets` faz o split `train`/`val`/`test` **por documento (`doc_id`)** quando há $\ge 2$ documentos (`n >= 5` para `val`), sinaliza `leakage_risk: true` quando há apenas 1 documento e apaga derivados obsoletos (`data/processed/qa/*` e `sft_*.jsonl`).
- **Contrato RAG vs Treino**: `build_index` indexa `chunks/all.jsonl` (incluindo `test`) para que o RAG possa recuperar respostas nos documentos de teste durante o benchmark, enquanto os pesos LoRA treinam somente em `train`/`val`.

### 3.4. Recuperação Híbrida (`vector_store.py`) e `min_score`
- `VectorIndex.search_hybrid` combina similaridade densa (cosseno) e índice lexical em memória `BM25Index` (tokenização via `lexical_tokens`) usando **Reciprocal Rank Fusion (RRF)** normalizado em `(0, 1]`.
- **Invariante crítico de `min_score`**: `retrieval.min_score` é sempre comparado contra o **`dense_score` (cosseno)**, e não contra o score RRF. Isso preserva a escala de cosseno documentada (`0.70–0.82` para E5) e a calibração automática do benchmark.
- **Invariante de ordenação**: `RetrievedChunk.score` nos resultados retornados é sempre monotônico decrescente (`results[i].score >= results[i + 1].score`).

### 3.5. Contextualização de Histórico no RAG (`rag.py`)
- `contextualize_query` expande a consulta para o `Retriever` apenas quando há histórico e `_needs_contextualization` detecta marcadores anafóricos/de continuação (`isso`, `disso`, `e qual...`, etc.) ou perguntas muito elípticas ($\le 1$ token de tópico). Perguntas autônomas são preservadas intactas.
- Padrão `retrieval.contextualize_mode: "heuristic"` (zero latência extra); `"llm"` reescreve via LLM com fallback automático para heurística em caso de `LLMError`.

### 3.6. Streaming SSE e Contratos da API Web (`llm.py`, `rag.py`, `api.py`, `app.js`, `cli.py`)
- `OpenAICompatibleClient` compartilha `_build_payload`/`_post_chat` entre `generate` e `generate_stream`.
- `RagEngine.answer` e `RagEngine.answer_stream` compartilham `_prepare_turn` e `_finalize_answer`.
- `POST /api/chat/stream` valida `ChatRequest` e carrega `services.engine()` antes de abrir o `StreamingResponse` (`text/event-stream`), preservando status HTTP `409`/`422` em falhas prévias e emitindo eventos SSE `sources`, `token`, `done` e `error`. `POST /api/chat` síncrono permanece disponível.
- `_Services` em `api.py` usa `self._lock` com `_get_llm()` interno para evitar deadlock ao ser chamado dentro de `engine()`, e recarrega o `Retriever` automaticamente quando o `mtime` de `artifacts/index/meta.json` muda.
- **Contrato de `/api/health`**: manter a chave `index.warning` reservada exclusivamente para `index.stale == True` (há testes que verificam `"warning" not in data["index"]`). A sinalização de embeddings `hashing` usa `didactic_embeddings` e `embedding_fallback` no JSON e estado `warn` na UI (`app.js`).

### 3.7. Fallback de Embeddings (`embeddings.py`)
- `embeddings.backend: auto` cai para `HashingEmbedder` se `sentence_transformers` não estiver instalado, emitindo um `[aviso]` único em `sys.stderr` (nunca em `stdout`, para não corromper saídas como `llm-lab doctor --json`) e registrando `embedding_fallback` em `meta.json`.

### 3.8. Dados SFT, Treino e Compatibilidade `transformers` (`qa.py`, `training.py`)
- `build_sft_examples` inclui até `qa.sft_max_distractors` trechos distratores no contexto (embaralhando a posição da fonte correta `[S#]`, adicionando citação inline e `Fontes: [S#]`) e sintetiza exemplos negativos (`NO_ANSWER_TEXT`) na fração `qa.sft_refusal_ratio` usando exclusivamente chunks de outros `doc_id`.
- `encode_examples` no estágio `sft` mascara os tokens de `system` + `user` + prompt de geração com label `-100`, calculando loss apenas na resposta do assistente.
- **Validação antes de imports pesados**: `train_lora` valida os datasets e `merge_adapter` valida `adapter_config.json` **antes** de importar `torch`/`peft`/`transformers`.
- **Compatibilidade `transformers` 4.44–5.x**:
  - Usar `_from_pretrained_dtype_kwargs` (`dtype=` em `>= 4.56 / 5.x` vs `torch_dtype=` em `4.44–4.55`).
  - `_make_training_args` adapta `eval_strategy`/`evaluation_strategy` e `warmup_steps`, e `train_lora` adapta `processing_class`/`tokenizer` no `Trainer`.

### 3.9. Benchmark e Juiz (`benchmark.py`)
- Se `run_judge` retornar `{"error": ...}`, `score_item` **não** aplica os critérios do juiz (`"error" not in judge_scores`) e faz fallback para a avaliação determinística por `token_recall`.
- `suggest_min_score` avalia o maior `dense_score` recuperado por item para recomendar `retrieval.min_score` quando há perguntas respondíveis e `unanswerable`.

---

## 4. Convenções de Desenvolvimento e Testes

- **Executar testes sem GPU/rede**:
  - Ambiente completo (`.venv`): `.venv/bin/python -m pytest -q` (ou `make test`).
  - Ambiente mínimo sem dependências opcionais (`fastapi`, `pypdf`, `ebooklib`, `torch`): `pytest --ignore=tests/test_api.py -q`.
- **Variáveis de simulação rápida**: `LLM_BACKEND=mock EMBEDDING_BACKEND=hashing`.
- **Idioma**: código, comentários, docstrings, prompts (`prompts/*.md`) e mensagens de erro didáticas são em **português do Brasil**.
- **Persistência atômica**: usar `write_json` / `write_jsonl` / `atomic_write_text` de [`src/llm_lab/utils.py`](src/llm_lab/utils.py).
- **Manter documentação sincronizada**: ao alterar fluxos ou chaves de [`configs/lab.yaml`](configs/lab.yaml), revisar [`README.md`](README.md), [`.env.example`](.env.example), [`docs/`](docs/) e este `AGENTS.md`.
