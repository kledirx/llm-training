# 05 — Dados de treino e avaliação (QA silver, QA manual e SFT)

Depois de ter o índice e um LLM local rodando, esta etapa cria os dados que serão usados
no treino SFT e no benchmark: pares pergunta/resposta gerados automaticamente (**silver**)
e perguntas escritas por você (**manual**).

## Como fazer

Pré-requisitos: `llm-lab prepare` e `llm-lab index` concluídos, `llama-server` rodando
(`make serve-baseline`).

### 1. Gerar QA silver com o LLM local

```bash
llm-lab generate-qa                           # ou: make generate-qa
llm-lab generate-qa --splits train,val        # só gera dados de treino/validação
llm-lab generate-qa --max-chunks 30 --questions 2   # experimento menor
```

O comando seleciona, por split, até `qa.max_chunks_per_split` chunks (padrão 150, escolha
determinística por seed) e pede a `qa.questions_per_chunk` perguntas (padrão 2) por chunk
ao LLM, usando `prompts/generate_qa_pt.md`. A resposta deve ser JSON
`{"items": [{"question": ..., "answer": ...}]}`; há até `qa.max_retries` (1) nova tentativa
por chunk em caso de JSON inválido. Falhas por chunk não abortam tudo: viram
`errors` no resumo.

Arquivos gerados em `data/processed/qa/` e `data/processed/train/`:

| Arquivo | Conteúdo |
|---|---|
| `qa/train_pairs.jsonl`, `qa/val_pairs.jsonl`, `qa/test_pairs.jsonl` | Pares silver do split, com `qa_id`, `question`, `answer` (referência), `source_doc_id`, `source_chunk_id`, `origin: "silver:<backend>"` |
| `qa/summary.json` | Contagens por split, backend/modelo usados, erros, data/hora |
| `train/sft_train.jsonl`, `train/sft_val.jsonl` | Exemplos de chat `{"messages": [system, user, assistant]}` para o SFT |

Como os exemplos SFT são montados (`build_sft_examples`): cada par respondível vira uma
conversa com o prompt de sistema do RAG (`prompts/rag_system_pt.md`), uma mensagem do
usuário com **um único chunk** no formato `[S1] Fonte: ...` (mesmo template do RAG) e a
resposta do assistente com `[S1]` (se a resposta gerada não tiver citação, o laboratório
acrescenta `\n\nFontes: [S1]`). Pares `unanswerable` e chunks ausentes são ignorados no
SFT.

### 2. Criar o conjunto manual de avaliação

```bash
llm-lab manual-qa-template                                  # imprime o modelo na tela
llm-lab manual-qa-template --output data/eval/manual_qa.jsonl
# (--force sobrescreve se o arquivo já existir)
```

Edite `data/eval/manual_qa.jsonl` (uma linha JSON por pergunta; linhas com `#` são
comentários). Campos:

- `question` (obrigatório, ≥ 5 caracteres)
- `answer` (referência; obrigatório se `unanswerable` for falso)
- `source_doc_id` e/ou `source_chunk_id` (opcionais, mas recomendados — veja
  `data/processed/ingest_manifest.json` / `data/processed/chunks/all.jsonl` para obter os
  IDs; sem eles as métricas de recuperação/citação não são calculadas para o item)
- `unanswerable`: `true` para perguntas cuja resposta **não existe no corpus** (testa a
  recusa)
- `id`/`qa_id` opcional (padrão `manual-<linha>`)

Exemplo pronto: [`data/eval/manual_qa.example.jsonl`](../data/eval/manual_qa.example.jsonl)
e [`data/eval/README.md`](../data/eval/README.md).

### 3. Como manual e silver se combinam no benchmark

`build_eval_items` (`src/llm_lab/benchmark.py`):

1. Carrega o QA manual (tem prioridade e é incluído primeiro).
2. Carrega `qa/test_pairs.jsonl` (silver) descartando itens `unanswerable`, perguntas com
   menos de 5 caracteres ou respostas vazias.
3. Remove duplicatas por pergunta normalizada (minúsculas, sem acento/pontuação): se a
   mesma pergunta existe no manual e no silver, fica a do manual.
4. Erro se não houver nenhum item.

## Por que fazer

- Gerar pares QA com o LLM local acelera a criação de dados de treino, mas **dados
  silver são ruidosos**: o modelo pode gerar perguntas triviais ou respostas
  imprecisas. Por isso o benchmark dá prioridade ao QA manual e é importante revisar uma
  amostra do silver.
- O conjunto de teste é separado por documento; os pares de `train`/`val` geram o SFT sem
  que o modelo veja documentos de teste no treino.
- Perguntas `unanswerable` medem o comportamento mais importante de um assistente restrito
  ao corpus: saber **não responder**.

## O que você vai aprender

- O que é “dados silver” (rotulados pelo próprio modelo) e por que eles não substituem uma
  avaliação humana.
- Como transformar pares QA em exemplos de chat no formato ChatML aplicado pelo template
  do modelo base.
- Como montar um pequeno conjunto de avaliação com casos respondíveis e casos sem resposta.
- Por que a resposta de referência é apenas um alvo aproximado (o benchmark combina
  múltiplas métricas).

## Resolução de problemas

- **“Nenhum par pergunta/resposta foi gerado”** — o servidor LLM não respondeu ou respondeu
  JSON inválido em todos os chunks. Verifique se `llama-server` está no ar
  (`llm-lab status`), reduza `--max-chunks` e teste uma pergunta com `llm-lab chat -q ...`.
- **Muitos erros de JSON no `summary.json`** — modelos pequenos às vezes fogem do formato;
  o prompt já exige JSON puro. Tente temperatura menor (`qa.temperature: 0.2` já é baixa),
  menos perguntas por chunk (`--questions 1`) ou o modelo final após SFT.
- **Geração muito lenta** — reduza `qa.max_chunks_per_split`/`--max-chunks`; o limite padrão
  de 150 chunks por split com 2 perguntas pode gerar centenas de chamadas ao LLM.
- **`generate-qa` com backend mock** — funciona e é ótimo para testar o encanamento; os
  pares são extrativos e não representam um LLM real.
- **Apaguei/alterei o manual_qa.jsonl e quero restaurar** — copie
  `data/eval/manual_qa.example.jsonl` ou rode `manual-qa-template --output ... --force`.
- **`prepare` removeu os arquivos de QA** — ao mudar chunks/splits os derivados ficam
  obsoletos; rode `generate-qa` novamente.
- **Aviso “sem source_doc_id/source_chunk_id”** — o item manual será avaliado por
  recusa/citação/resposta, mas sem checar se o trecho certo foi recuperado; preencha os IDs
  consultando `data/processed/chunks/all.jsonl`.
