# data/ — Dados do laboratório

- `raw/` — **coloque seus documentos originais aqui** (subpastas `pdf/`, `epub/`, `txt/`).
  Os arquivos não são modificados nem versionados no git.
- `interim/` — reservado para extrações intermediárias (não é usado pelo fluxo atual).
- `processed/` — gerado automaticamente por `llm-lab ingest`, `prepare`, `index` e
  `generate-qa`: corpus limpo, chunks, splits, QA silver e datasets de treino.
- `eval/` — conjunto de avaliação: `manual_qa.example.jsonl` (modelo versionado) e
  `manual_qa.jsonl` (o seu, opcionalmente com conteúdo privado, ignorado pelo git).

Consulte o [README principal](../README.md) e [`docs/02-dados-e-ingestao.md`](../docs/02-dados-e-ingestao.md).
