# 06 — Treino LoRA de domínio, fine-tuning SFT e exportação GGUF

Esta é a etapa de ajuste fino: adapta o `Qwen/Qwen2.5-1.5B-Instruct` aos seus documentos
com **LoRA** (sem treinar todos os pesos), mescla os adaptadores e exporta um GGUF
quantizado para o `llama-server`.

## Como fazer

Pré-requisitos: `llm-lab prepare`, `llm-lab index` e `llm-lab generate-qa` concluídos;
dependências de treino instaladas pelo bootstrap (sem `--minimal`). O treino **não precisa**
do `llama-server` ligado — mas pode ser legal deixá-lo parado para liberar VRAM.

### 1. Treino de domínio (continuação em texto)

```bash
llm-lab train --stage domain             # ou: make train-domain
llm-lab merge --stage domain --overwrite # ou: make merge-domain
```

- Dataset: `data/processed/train/domain_train.jsonl` (chunks do split `train`), validação
  `domain_val.jsonl` se existir.
- O que o modelo aprende: vocabulário, estilo, grafia de termos e trechos recorrentes dos
  seus documentos (loss de **todos** os tokens do texto, com EOS ao final).
- Saída: adaptador LoRA em `artifacts/adapters/domain/` (`adapter_config.json`,
  `adapter_model.safetensors`, tokenizer, `training_summary.json`) e, após o merge, modelo
  HF completo em `artifacts/models/domain-merged/` (`float32`).

### 2. Fine-tuning SFT (pares pergunta/resposta)

```bash
llm-lab train --stage sft                       # ou: make train-sft
llm-lab merge --stage sft --overwrite           # ou: make merge-sft
llm-lab export-gguf                             # ou: make export-gguf (f16 → Q4_K_M)
```

- Dataset: `data/processed/train/sft_train.jsonl` (e `sft_val.jsonl` se existir).
- **Base automática**: se `artifacts/models/domain-merged/config.json` existir, o SFT parte
  do modelo já mesclado com o domínio; senão, parte do modelo base. Você pode forçar com
  `--base-model`.
- O que o modelo aprende: o formato de resposta do assistente — usar o contexto, citar
  `[S1]` e encerrar com `Fontes: [S1]`, e recusar quando o contexto não tem a resposta.
  Os tokens do system + user (incluindo o prompt de geração do assistente) recebem
  **label -100**; o loss é calculado **só na resposta do assistente**.
- Saída: adaptador em `artifacts/adapters/sft/` e modelo mesclado em
  `artifacts/models/sft-merged/`.

### 3. Exportar GGUF e quantizar

```bash
llm-lab export-gguf
# opções: --merged-model <dir>  --output <arquivo.gguf>  --quant Q4_K_M  --keep-f16
```

- Usa `third_party/llama.cpp/convert_hf_to_gguf.py` para gerar um GGUF `f16`
  intermediário (`<saida>.f16.gguf`) e `llama-quantize` para gerar o
  `Q4_K_M` em `artifacts/models/lab-sft-q4_k_m.gguf` (o `f16` é apagado, salvo
  `--keep-f16` ou `--quant f16`).
- Escolhe `sft-merged` se existir; senão `domain-merged`. Grava
  `artifacts/reports/export_info.json`.
- Depois: pare o servidor baseline, suba o final com `make serve-final` e rode o benchmark
  final.

### Hiperparâmetros atuais (`configs/lab.yaml`)

| Parâmetro | Domínio | SFT |
|---|---|---|
| `max_seq_length` | 1024 | 1280 |
| `num_train_epochs` | 2 | 2 |
| `per_device_train_batch_size` | 1 | 1 |
| `gradient_accumulation_steps` | 8 | 8 |
| `learning_rate` | 1e-4 | 5e-5 |
| `warmup_ratio` | 0.03 | 0.03 |

Comuns: `lora.r: 16`, `lora.alpha: 32`, `lora.dropout: 0.05`, módulos alvo
`q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`; `device: auto` (XPU >
CUDA > CPU); `precision: auto` (`bf16` em XPU/CUDA com suporte, `fp32` em CPU);
`gradient_checkpointing: true`; `attn_implementation: sdpa` (troque para `eager` se o XPU
reclamar); `lr_scheduler_type: cosine`; `optim: adamw_torch`; `save_strategy: epoch` com
até 2 checkpoints; `report_to: []` (nada é enviado para fora).

Flags úteis da CLI: `--epochs`, `--max-seq-length`, `--learning-rate`,
`--gradient-accumulation-steps`, `--no-gradient-checkpointing`, `--output`, `--overwrite`,
`--resume <checkpoint>`. Variáveis de ambiente: `TRAIN_DEVICE=cpu|xpu|cuda`,
`TRAIN_BACKEND=auto|peft`.

### Por que LoRA em vez de QLoRA ou modelo do zero?

- **Do zero** com apenas seus documentos exigiria trilhões de tokens e muito mais que 8 GB
  de VRAM — inviável.
- **LoRA** congela o modelo base e treina matrizes de baixo rank inseridas nas camadas de
  atenção/MLP: no `Qwen2.5-1.5B-Instruct`, o adaptador fica em torno de alguns milhões de
  parâmetros (~1% do total), cabe com folga nos 8 GB da Arc A750 em `bf16`.
- **QLoRA** (base quantizada em 4 bits) economizaria VRAM, mas adiciona complexidade e
  perda de precisão sem necessidade neste tamanho de modelo. Por isso usamos LoRA em
  `bf16`/`fp32`.
- **PyTorch XPU nativo** (não IPEX-LLM, arquivado em 28/01/2026 e com problemas de
  segurança conhecidos).

### Ordem e detalhes do fluxo

1. `train --stage domain` valida os dados **antes** de carregar o modelo (erro cedo se o
   dataset não existe) e recusa sobrescrever um diretório de saída não vazio sem
   `--overwrite`.
2. `merge --stage domain` carrega o base em `float32` na CPU, aplica
   `PeftModel.merge_and_unload()` e salva `safetensors` + tokenizer.
3. `train --stage sft` detecta `domain-merged` automaticamente e cria um novo LoRA sobre
   ele. O tokenizer vem do modelo base.
4. `merge --stage sft` mescla o SFT sobre `domain-merged` (o mesmo `--base-model` resolvido
   na etapa 3).
5. `export-gguf` converte e quantiza.

## Validação real feita neste repositório

Além dos testes com mocks, o fluxo `train_lora` + `merge_adapter` foi executado de ponta a
ponta em **CPU** com um modelo menor e dados mínimos, para validar o código contra
Transformers 5.27.1 / PEFT 0.22.0 / torch 2.16.0+cpu:

- Modelo: `Qwen/Qwen2.5-0.5B-Instruct` (502.830.976 parâmetros; 8.798.208 treináveis =
  1,75% com o LoRA padrão).
- Domínio: 4 textos de treino, 1 de validação, `max_seq_length=96`, 1 época, acumulação 1,
  `gradient_checkpointing=false` → `train_loss=3,2117`, `eval_loss=2,9232`, 4,64 s;
  merge concluído em `float32`.
- SFT: 2 exemplos de chat, `max_seq_length=128`, 1 época, partindo do `domain-merged` →
  `train_loss=1,8679`, 3,23 s; merge concluído.
- O resultado é apenas **validação de encanamento** (dataset minúsculo, 1 época): não
  avalia qualidade nem mede tempo no hardware alvo.

**Não validado neste ambiente**: treino do `Qwen2.5-1.5B-Instruct` com os parâmetros
padrão no Intel Arc A750 (XPU), tempo/VRAM reais nesse hardware e a exportação GGUF
(requer o `llama.cpp` compilado; o comando depende de `convert_hf_to_gguf.py` e
`llama-quantize` presentes no build).

## Erros de memória (estimativa para o Arc A750 de 8 GB)

- O modelo de 1,5B em `bf16` ocupa ~3,1 GB; o LoRA e o otimizador AdamW (apenas nos
  parâmetros treináveis) somam alguns décimos de GB; ativações com
  `gradient_checkpointing` e `max_seq_length=1024`/batch 1 devem caber em 8 GB.
- Se ocorrer OOM: reduza `--max-seq-length` (ex.: 768), mantenha
  `gradient_checkpointing`, feche navegador/outros processos e não rode o `llama-server`
  junto do treino. Em último caso, treine em CPU (`TRAIN_DEVICE=cpu`) — funciona, mas é
  muito mais lento.

## Resolução de problemas

- **`torch.xpu.is_available()` é `False` com `device: auto`** — o auto cai para CPU; se
  você forçou `TRAIN_DEVICE=xpu`, o erro explica como verificar driver/grupos. Use
  `TRAIN_DEVICE=cpu` para seguir sem GPU.
- **`Dependências de treino ausentes`** — rode `bash scripts/01_bootstrap.sh --xpu` (ou
  `--cpu`), não `--minimal`.
- **`Dataset não encontrado` (domain)** — rode `llm-lab prepare`.
- **`Dataset não encontrado` (sft)** — rode `llm-lab generate-qa` (precisa do LLM) e
  confirme que há pares nos splits `train`/`val` em `data/processed/qa/summary.json`.
- **`Nenhum exemplo utilizável após a tokenização`** — `max_seq_length` pequeno demais
  para o template de chat ou dataset vazio; aumente `--max-seq-length`.
- **`O diretório de saída já existe`** — use `--overwrite` ou outro `--output`.
- **Erro de atenção no XPU (`sdpa`)** — em `configs/lab.yaml`, mude
  `training.attn_implementation` para `eager`.
- **Erro ao carregar o modelo base** — rode `llm-lab download --base` e verifique espaço em
  disco/RAM; o merge em `float32` na CPU precisa de ~7 GB de RAM para o modelo de 1,5B
  (ok nos 32 GB).
- **`Adaptador não encontrado` no merge** — treine a etapa antes ou passe `--adapter`.
- **`Falha ao mesclar o adaptador`** — o adaptador foi treinado sobre outro modelo base;
  refaça o treino com o base correto.
- **`llama.cpp não encontrado` / `llama-quantize não encontrado` no export** — compile com
  `bash scripts/20_build_llama_cpp.sh` e tente de novo.
- **Benchmark final pior que o baseline** — pode acontecer com dataset pequeno ou
  hiperparâmetros agressivos (overfitting/catastrophic forgetting). Verifique `sft_val`
  loss, reduza épocas/LR, aumente/limpe o QA manual e avalie com o benchmark. O
  adaptador de domínio pode ser pulado (`make train-sft` direto do base) se piorar as
  métricas.
