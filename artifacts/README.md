# artifacts/ — Artefatos gerados

Tudo aqui é produzido pelo laboratório (ignorado pelo git; pode ser recriado):

| Caminho | Gerado por | Conteúdo |
|---|---|---|
| `models/base/` | `llm-lab download --base` | `Qwen2.5-1.5B-Instruct` em safetensors |
| `models/baseline/` | `llm-lab download --gguf` | GGUF baseline `Q4_K_M` |
| `models/embeddings/` | `llm-lab download --embedding` | `multilingual-e5-small` |
| `models/domain-merged/`, `models/sft-merged/` | `llm-lab merge` | modelos HF mesclados (`float32`) |
| `models/lab-sft-q4_k_m.gguf` | `llm-lab export-gguf` | GGUF final quantizado |
| `adapters/domain/`, `adapters/sft/` | `llm-lab train` | adaptadores LoRA + `training_summary.json` |
| `index/` | `llm-lab index` | `embeddings.npy`, `chunks.jsonl`, `meta.json` |
| `reports/` | `llm-lab benchmark` / `export-gguf` | relatórios JSON/Markdown e `export_info.json` |
| `logs/` | você | sugestão para logs de execução |
| `models/downloads.json` | `llm-lab download` | registro dos downloads |
