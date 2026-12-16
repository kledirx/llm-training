# 03 — Chunks, splits e índice vetorial

Divide o corpus em trechos recuperáveis, separa documentos em treino/validação/teste e
constrói o índice de busca semântica local.

## Como fazer

```bash
llm-lab prepare    # ou: make prepare — chunks + splits + datasets de domínio
llm-lab index      # ou: make index   — embeddings + índice vetorial
```

O que `prepare` gera:

- `data/processed/chunks/{all,train,val,test}.jsonl` — cada chunk tem `chunk_id`
  (`<doc_id>-c0000`, `-c0001`, …), `doc_id`, `chunk_index`, `split`, `title`,
  `source_path`, `source_type`, `page`, `segment`, `chars` e `text`.
- `data/processed/train/domain_train.jsonl` e `domain_val.jsonl` — `{"text": ...}` com os
  chunks dos splits de treino e validação (usados no **treino de domínio**).
- `data/processed/chunks/split_manifest.json` — contagens, caracteres por split,
  `leakage_risk`, avisos e hash dos chunks.

Parâmetros em `configs/lab.yaml`:

- `chunking.chunk_size`: 900 caracteres (≈ 200–250 tokens em português).
- `chunking.chunk_overlap`: 150 caracteres entre chunks vizinhos (preserva contexto na
  fronteira).
- `chunking.min_chunk_chars`: 100 (o corte final é fundido ao anterior para não gerar
  fragmentos minúsculos).
- `split.test_ratio`: 0,2 · `split.val_ratio`: 0,1 · `split.seed`: 42.

O que `index` gera em `artifacts/index/`:

- `embeddings.npy` — matriz `float32` (chunks × dimensão), normalizada.
- `chunks.jsonl` — cópia dos chunks indexados (texto + metadados para as citações).
- `meta.json` — backend/modelo/dimensão, número de chunks/documentos, `built_at`,
  `corpus_hash` (usado para detectar índice desatualizado).

Backends de embeddings (`embeddings.backend`):

- `auto` (padrão): usa `sentence_transformers` com o modelo local baixado em
  `artifacts/models/embeddings/multilingual-e5-small`; se indisponível, cai para `hashing`
  com aviso.
- `sentence_transformers`: força o modelo E5 (`intfloat/multilingual-e5-small`), com
  prefixos `query: ` e `passage: ` exigidos pelo E5; roda em `embeddings.device` (padrão
  `cpu`).
- `hashing`: vetores determinísticos por hash de tokens (`hashing_dim: 512`), sem download
  e sem qualidade semântica — **apenas para testar o encanamento**.

Busca (`retrieval`): `top_k: 5` e `min_score: 0.0`. `min_score` é a similaridade de cosseno
mínima para um trecho ser enviado ao LLM; com `0.0` nunca há corte antes do modelo. Para o
E5, valores típicos de corte ficam entre 0,70 e 0,82 — calibre com o seu corpus e o
benchmark (veja [`07-benchmark.md`](07-benchmark.md)).

## Por que fazer

- LLMs e embeddings têm limite de contexto: dividir em chunks de ~900 caracteres mantém
  cada trecho coeso e permite citar exatamente a fonte recuperada.
- A sobreposição evita perder uma resposta que começa no fim de um chunk e termina no
  começo do próximo.
- O split **por documento** evita vazamento: se chunks do mesmo documento aparecessem em
  treino e teste, o modelo poderia “decorar” o teste e o benchmark perderia validade.
- O índice é um arquivo NumPy simples (produto escalar entre vetores normalizados): é
  suficiente para dezenas de milhares de chunks, roda offline e é fácil de inspecionar.

## O que você vai aprender

- Como funciona a similaridade de cosseno entre embeddings e por que normalizar vetores
  transforma a busca em produto matricial.
- Por que se usa `query: ` / `passage: ` com a família E5.
- O que é vazamento de dados (data leakage) e como um split por documento o evita.
- Como verificar se o índice está sincronizado com os chunks atuais (o `status`, a Web e o
  `api/health` mostram `stale`).

## Regras do split (resumo)

- 0 documentos: splits vazios.
- 1 documento: tudo em `train`, com aviso de vazamento (`leakage_risk: true`); o `prepare`
  cai para um split por chunks apenas para permitir testar o encanamento.
- 2 documentos: um em treino, um em teste, sem validação.
- 5 ou mais documentos: validação mínima de 1 documento (`val_ratio` só é aplicada a partir
  de 5 documentos); teste mínimo de 1 documento.
- A ordem é sempre determinística para a mesma seed e o mesmo conjunto de IDs.

## Resolução de problemas

- **“Sem split de validação (poucos documentos)”** — é esperado com menos de 5 documentos;
  o treino usa só `train`. Para um laboratório mais realista, reúna pelo menos 10–20
  documentos.
- **`prepare` apagou meus QA/SFT antigos** — sempre que chunks/splits mudam, os derivados
  em `data/processed/qa/` e `data/processed/train/sft_*.jsonl` são removidos
  (`stale_derived_files_removed`); rode `generate-qa` de novo. O `domain_*.jsonl` é
  recriado.
- **`Índice desatualizado` / chunks mudaram depois do índice** — rode `llm-lab index`
  novamente (aparece no `llm-lab status` e na interface Web).
- **`EmbedderError: ... não está instalado`** — rode o bootstrap sem `--minimal` para
  instalar `sentence-transformers`, ou use `EMBEDDING_BACKEND=hashing`.
- **Embedding tenta baixar da internet** — o caminho local esperado é
  `artifacts/models/embeddings/multilingual-e5-small`; rode `llm-lab download --embedding`.
  Sem rede, use `EMBEDDING_BACKEND=hashing`.
- **`training.device=xpu` / modelo de embeddings** — o E5 small roda bem em CPU; mantenha
  `embeddings.device: cpu` para não disputar VRAM com o `llama-server`.
- **Quero chunks maiores/menores** — ajuste `chunk_size`/`chunk_overlap` em
  `configs/lab.yaml`, depois `prepare` e `index` de novo (e regenere QA/SFT).
- **Índice enorme / lento** — para dezenas de milhares de chunks, a busca em NumPy ainda é
  rápida (matriz × vetor); acima disso, considere FAISS, mas não é necessário neste
  laboratório.
