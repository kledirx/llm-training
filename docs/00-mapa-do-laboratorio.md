# 00 — Mapa do laboratório

Este documento explica como as peças se encaixam antes de você rodar qualquer comando.

## Como fazer

1. Leia o diagrama de camadas abaixo.
2. Siga os documentos na ordem (`01` → `08`); cada um termina com o próximo passo.
3. Use `make help` ou `llm-lab --help` para lembrar os comandos.
4. Em qualquer etapa, rode `llm-lab status` (ou `make status`) para ver onde está o
   laboratório e qual é o próximo passo sugerido.

```text
Dados brutos          (data/raw/{pdf,epub,txt})
      │  llm-lab ingest
      ▼
corpus limpo          (data/processed/corpus.jsonl + ingest_manifest.json)
      │  llm-lab prepare
      ▼
chunks + splits       (data/processed/chunks/*.jsonl)
      │                   ├─ domain_train.jsonl / domain_val.jsonl  (continuação)
      │  llm-lab index    │
      ▼                   │
índice vetorial       (artifacts/index/)         llm-lab generate-qa (LLM local)
      │                                           ├─ QA silver (train/val/test)
      │                                           └─ sft_train.jsonl / sft_val.jsonl
      ▼  llm-lab chat / web / benchmark                │
RAG: top-k + prompt + citações + recusa                │
                                                       ▼
                        treino domínio (LoRA) → merge → treino SFT (LoRA) → merge
                                                       │
                                                       ▼  llm-lab export-gguf
                              GGUF f16 → Q4_K_M (artifacts/models/lab-sft-q4_k_m.gguf)
                                                       │
                                                       ▼  llama-server (Vulkan)
                              benchmark final × baseline + interface Web
```

### Os dois caminhos de avaliação

O laboratório separa **dados de treino** de **dados de avaliação** logo na camada 3:

- O split é feito **por documento** (`split_document_ids`), com seed fixa. Um documento
  inteiro vai para treino, validação ou teste; nenhum chunk de um documento de teste entra
  no treino. Se só houver 1 documento, o `prepare` avisa sobre risco de vazamento.
- `generate-qa` gera pares QA por split. Os pares de `test` viram itens de avaliação
  automáticos (silver). Os pares de `train`/`val` viram o dataset SFT.
- `data/eval/manual_qa.jsonl` contém perguntas escritas por você (com prioridade sobre as
  silver com a mesma pergunta normalizada). Inclua perguntas **respondíveis** (com
  `source_doc_id`/`source_chunk_id`) e **sem resposta no corpus** (`unanswerable: true`)
  para testar a recusa.

### O que cada artefato significa

| Caminho | Conteúdo |
|---|---|
| `data/raw/{pdf,epub,txt}/` | Seus documentos originais (não são modificados) |
| `data/processed/corpus.jsonl` | Texto limpo por documento/segmento, com `doc_id`, título e origem |
| `data/processed/ingest_manifest.json` | Relatório de ingestão: documentos, duplicatas, erros |
| `data/processed/chunks/all.jsonl` | Chunks com `chunk_id`, `doc_id`, `split`, posição e texto |
| `data/processed/chunks/split_manifest.json` | Contagens por split, avisos e hash dos chunks |
| `data/processed/train/domain_*.jsonl` | `{"text": ...}` dos chunks de treino/validação |
| `data/processed/qa/` | Pares QA silver, resumo e arquivos do split de teste |
| `data/processed/train/sft_*.jsonl` | Exemplos `{"messages": [system, user, assistant]}` |
| `data/eval/manual_qa.jsonl` | Suas perguntas de avaliação (não versionado) |
| `artifacts/index/` | `embeddings.npy`, `chunks.jsonl`, `meta.json` do índice vetorial |
| `artifacts/adapters/{domain,sft}/` | Adaptadores LoRA treinados + `training_summary.json` |
| `artifacts/models/domain-merged/`, `sft-merged/` | Modelos HF completos após o merge |
| `artifacts/models/lab-sft-q4_k_m.gguf` | GGUF quantizado final para o `llama-server` |
| `artifacts/reports/benchmark_*.json/.md` | Relatórios de benchmark com métricas e itens |

## Por que fazer

Sem um mapa, é comum misturar dados de treino com dados de teste (vazamento), esquecer
que o benchmark precisa rodar **duas vezes** (baseline e final) ou tentar gerar QA antes de
haver um servidor LLM no ar. Este laboratório organiza as dependências em oito camadas e
cada comando valida o que precisa existir antes de continuar.

## O que você vai aprender

- O fluxo completo de um projeto de LLM local: dados → recuperação → dados sintéticos →
  ajuste fino → quantização → avaliação → produto.
- A diferença entre **RAG** (buscar trechos e responder citando) e **fine-tuning**
  (ajustar os pesos com LoRA e mascaramento de prompt).
- Por que a avaliação precisa de dados **held-out por documento** e de perguntas sem
  resposta para medir recusa.
- O papel de cada artefato intermediário e como inspecioná-lo.

## Decisões de arquitetura

- **Inferência**: `llama.cpp` com backend Vulkan (`llama-server`, API compatível com
  OpenAI). O baseline é um GGUF oficial quantizado `Q4_K_M`; o final é exportado dos seus
  pesos mesclados e quantizado no mesmo formato para comparação justa.
- **Treino**: PyTorch com backend **XPU nativo** + Transformers + PEFT (LoRA `bf16` no
  Arc; `fp32` na CPU). **Não usamos QLoRA** (quantização 4 bits) porque o modelo de 1,5B
  com LoRA cabe nos 8 GB da Arc; e **não usamos IPEX-LLM**, arquivado em 28/01/2026 e com
  problemas de segurança conhecidos.
- **Embeddings**: `intfloat/multilingual-e5-small` via `sentence-transformers`. O fallback
  `hashing` existe para validar o encanamento sem download.
- **Mock**: `LLM_BACKEND=mock` produz respostas extrativas determinísticas para testar CLI,
  API, Web e benchmark sem modelo. Ele não representa a qualidade de um LLM real.
- **Exclusividade**: O sistema instrui e avalia o modelo para responder apenas com base no
  corpus (prompt, citações, `min_score`, recusa e benchmark), mas o modelo base carrega
  conhecimento prévio do pré-treinamento que o LoRA não apaga. Um treino do zero só com
  seus documentos é inviável neste hardware.

## Resolução de problemas

- **“Por onde começo?”** — `docs/01-ambiente-e-hardware.md`.
- **“Onde estou?”** — `llm-lab status`.
- **“Qual é o próximo comando?”** — todo comando bem-sucedido imprime `Próximo passo: ...`.
- **“Posso pular o treino?”** — sim. O sistema RAG (ingestão → índice → `chat`/`web`) já
  funciona com o modelo baseline; o treino LoRA/SFT é a etapa de especialização.
- **“Posso rodar sem GPU?”** — sim, para aprender o encanamento: use `mock`/`hashing` ou
  `TRAIN_DEVICE=cpu` (lento). O caminho de produção é o Arc A750 com XPU + Vulkan.
- Para erros específicos, veja [`09-solucao-de-problemas.md`](09-solucao-de-problemas.md).
