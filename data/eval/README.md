# data/eval — Conjunto de avaliação manual

- `manual_qa.example.jsonl` — modelo versionado com um exemplo respondível e um
  `unanswerable`.
- `manual_qa.jsonl` — **seu** conjunto (não versionado). Crie com:

  ```bash
  llm-lab manual-qa-template --output data/eval/manual_qa.jsonl
  ```

## Formato (uma linha JSON por pergunta)

```json
{"question": "Qual é o prazo mínimo para solicitar férias?", "answer": "Trinta dias de antecedência.", "source_doc_id": "politica-ferias-<hash>", "source_chunk_id": null, "unanswerable": false}
{"question": "Qual é a previsão do tempo em Marte?", "answer": "", "source_doc_id": null, "source_chunk_id": null, "unanswerable": true}
```

- Linhas iniciadas por `#` são comentários.
- `question`: obrigatória (≥ 5 caracteres).
- `answer`: obrigatória para perguntas respondíveis (`unanswerable: false`).
- `source_doc_id` / `source_chunk_id`: opcionais; com eles o benchmark mede recuperação
  (`retrieval_hit_rate`, `retrieval_mrr`) e citação da fonte correta (`citation_hit_rate`).
  Consulte os IDs em `data/processed/ingest_manifest.json` e
  `data/processed/chunks/all.jsonl`.
- `unanswerable: true`: pergunta cuja resposta **não** está no corpus (testa a recusa;
  deixe `answer` vazio).
- `id`/`qa_id` opcional (padrão `manual-<linha>`).

Perguntas manuais têm prioridade sobre as silver (`qa/test_pairs.jsonl`) com a mesma
pergunta normalizada. Veja [`docs/05-dados-de-treino-e-qa.md`](../../docs/05-dados-de-treino-e-qa.md)
e [`docs/07-benchmark.md`](../../docs/07-benchmark.md).
