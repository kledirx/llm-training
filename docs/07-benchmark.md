# 07 — Benchmark: baseline × final

Mede, com números reproduzíveis, a qualidade da recuperação, das citações, da recusa, da
resposta e o desempenho (latência e tokens/s) do sistema **RAG + LLM** antes e depois do
treino.

## Como fazer

Pré-requisitos: índice construído (`llm-lab index`) e conjunto de avaliação disponível
(QA manual em `data/eval/manual_qa.jsonl` e/ou `qa/test_pairs.jsonl`).

```bash
# 1) Com o servidor BASELINE rodando (make serve-baseline):
llm-lab benchmark --tag baseline                       # ou: make benchmark-baseline

# 2) Depois do treino/merge/export, pare o baseline, suba o FINAL (make serve-final):
llm-lab benchmark --tag final --compare baseline       # ou: make benchmark-final
```

Opções: `--judge` / `--no-judge` (liga/desliga o LLM como juiz; padrão
`benchmark.judge: false`), `--top-k N`, `--limit N`, `--quiet`, `--compare <tag>`.

Relatórios gravados em `artifacts/reports/`:

- `benchmark_<tag>.json` e `benchmark_<tag>.md` (última execução da tag)
- `benchmark_<tag>_<timestamp>.json/.md` (histórico)
- O JSON contém `provider`, `retrieval` (top_k, min_score, backend/modelo de embeddings),
  `warnings`, `metrics`, `comparison`, `failure_examples` (até 20) e `items` (linha por
  pergunta com resposta, fontes recuperadas, acertos e motivos de falha).

O console imprime um resumo (taxa de aprovação, respondíveis, recusa correta, recusa
indevida, Hit@k, MRR, citação, tokens, juiz, latências, tokens/s) e a comparação com o
baseline quando `--compare` encontra o relatório.

## Conjunto de avaliação

Itens vêm de `build_eval_items`: QA manual (prioritário) + pares silver do split `test`,
sem perguntas duplicadas. Cada item tem `question`, `reference_answer`,
`source_doc_id`/`source_chunk_id` (opcional) e `unanswerable`.

- **Respondível com fonte-ouro**: `unanswerable=false` e `source_doc_id` ou
  `source_chunk_id` preenchido.
- **Respondível sem fonte-ouro**: `unanswerable=false` sem IDs (não mede recuperação nem
  citação da fonte correta; mede recusa indevida, citação válida e tokens).
- **Sem resposta**: `unanswerable=true` — deve ser recusado.

Para uma comparação justa, use o **mesmo** `manual_qa.jsonl` e não regenere QA/prepare
entre o baseline e o final.

## Como cada item é aprovado (`score_item`)

- **Pergunta `unanswerable`**: aprovada se e somente se a resposta final for detectada
  como recusa (`is_refusal_text`).
- **Pergunta respondível**: reprovada se qualquer um destes motivos ocorrer:
  - recusa indevida (`refused`);
  - resposta sem nenhuma citação válida `[Sn]` dentro das fontes enviadas;
  - citação de fonte inexistente (ex.: `[S9]` com 5 fontes);
  - fonte-ouro conhecida não apareceu no top-k recuperado (`retrieval_hit=false`);
  - fonte-ouro conhecida não foi citada (compara `chunk_id`, ou `doc_id` quando o item só
    tem o documento);
  - **sem juiz**: recall de tokens da referência abaixo de `min_token_recall` (0,50);
  - **com juiz**: `correctness < 4`, `faithfulness < 4` ou `citation_quality < 3`.

## Métricas do relatório (`metrics`)

| Métrica | O que mede |
|---|---|
| `pass_rate`, `passed`, `total` | Taxa geral de itens aprovados |
| `answerable_pass_rate`, `unanswerable_pass_rate` | Aprovação em respondíveis e em sem-resposta (= `refusal_accuracy`) |
| `false_refusal_rate` | Fração de perguntas respondíveis em que o sistema recusou |
| `retrieval_hit_rate`, `retrieval_mrr` | O trecho-fonte apareceu no top-k e em que posição (MRR médio) |
| `citation_hit_rate` | Fração de itens com fonte-ouro cuja resposta citou a fonte correta |
| `citation_valid_rate`, `invalid_citation_rate` | Respostas com ao menos uma citação válida e sem citações inexistentes / fração com citações inexistentes |
| `token_precision_mean`, `token_recall_mean`, `token_f1_mean`, `exact_match_rate` | Sobreposição de tokens normalizados (sem acentos, minúsculas, sem stopwords) entre resposta e referência |
| `judge_*` | Notas médias 1–5 do juiz local: fidelidade, correção e qualidade das citações; contagem de erros |
| `latency_retrieval_*`, `latency_generation_*`, `latency_total_*` | Latências média e p95 em ms |
| `tokens_per_second_mean` | `completion_tokens / tempo de geração` (quando o servidor informa tokens) |
| `context_chars_mean` | Tamanho médio do contexto enviado ao LLM |

`_compare` gera `comparison` com `baseline`, `current` e `delta` para cada métrica
numérica; o Markdown renderiza a tabela de comparação.

## Juiz local (opcional)

`--judge` (ou `benchmark.judge: true`) chama o **mesmo** LLM local com
`prompts/judge_pt.md` para cada item, esperando JSON
`{"faithfulness": 1..5, "correctness": 1..5, "citation_quality": 1..5, "rationale": "..."}`.
Notas inválidas geram erro registrado no item (`judge.error`), sem interromper o benchmark;
itens com erro de juiz caem nas regras sem juiz. O juiz é subjetivo e mais lento (dobra as
chamadas ao LLM); use-o como sinal complementar.

## Calibrando `retrieval.min_score`

1. Comece com `retrieval.min_score: 0.0` e rode `benchmark --tag baseline`.
2. Veja em `items` o `score` das fontes dos itens com fonte-ouro e também o score das
   perguntas `unanswerable`.
3. Suba `min_score` (para E5, a faixa típica é 0,70–0,82) até cortar perguntas sem resposta
   sem derrubar `answerable_pass_rate`; rode o benchmark de novo e compare.
4. Você pode testar sem editar o YAML usando `MIN_SCORE=...` no ambiente (ou
   `--min-score` no `chat`).

## Por que fazer

- Sem uma linha de base (modelo oficial, sem treino) não há como saber se o fine-tuning
  melhorou algo. O mesmo benchmark rodado nos dois modelos, com o mesmo conjunto e o mesmo
  índice, mostra ganho (ou perda) em citação, recusa e fidelidade.
- Medir só “parece melhor” é enganoso; métricas separadas mostram **onde** melhorou:
  recuperação (que não muda com o fine-tuning), formatação/citação, aderência à referência,
  recusa e velocidade.

## O que você vai aprender

- Como transformar um sistema de RAG em algo mensurável: recuperação, geração, citações,
  abstenção e desempenho.
- Por que “exact match” é fraco para texto livre e por que combinamos várias métricas
  (incluindo juiz opcional).
- Como interpretar `failure_reasons` e `failure_examples` para melhorar prompts, chunks,
  dados de treino e limiar de recuperação.

## Resolução de problemas

- **`Nenhum item de avaliação disponível`** — rode `llm-lab generate-qa` e/ou crie
  `data/eval/manual_qa.jsonl` (veja o template).
- **`Relatório de comparação não encontrado`** — rode primeiro `--tag baseline` e depois
  `--tag final --compare baseline`; tags diferem maiúsculas/minúsculas e só letras, números,
  ponto, hífen e sublinhado são aceitos.
- **`backend mock` no relatório** — os números validam o encanamento, não a qualidade de
  um LLM real. Suba o `llama-server` e rode sem `LLM_BACKEND=mock`.
- **Muitas recusas indevidas** — `min_score` alto demais ou prompt restritivo; verifique
  `false_refusal_rate` e os itens com `recusa indevida`.
- **Responde mesmo sem resposta no corpus** — veja `unanswerable_pass_rate`; ajuste
  `min_score`, o prompt e inclua/treine exemplos de recusa.
- **`retrieval_hit_rate` baixo (< 1)** — o problema está na recuperação/embedding, não no
  LLM: verifique backend (E5 x hashing), tamanho dos chunks e `top_k`.
- **Benchmark lento com `--judge`** — esperado (2 chamadas por item); use `--limit` para
  testar ou deixe o juiz desligado.
- **Comparação com todos os deltas em branco** — as tags podem ter conjuntos de itens
  diferentes (QA alterado) ou métricas ausentes (`null`).
