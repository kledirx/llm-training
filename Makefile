# Atalhos do Laboratório de Modelo Local.
# O venv fica em .venv/ (criado por scripts/01_bootstrap.sh). Use `make help`.

SHELL := /bin/bash
LAB ?= .venv/bin/llm-lab
LAB_PY ?= .venv/bin/python
.SHELLFLAGS := -eu -o pipefail -c
.DEFAULT_GOAL := help

.PHONY: help check-env bootstrap bootstrap-xpu bootstrap-cpu bootstrap-minimal doctor download \
        ingest prepare index generate-qa status manual-qa build-llama serve-baseline serve-final \
        train-domain merge-domain train-sft merge-sft export-gguf benchmark-baseline benchmark-final \
        chat web test

help:
	@echo "Laboratório de Modelo Local — atalhos (use 'make <alvo>')"
	@echo ""
	@echo "Ambiente:"
	@echo "  check-env          Diagnóstico do sistema (hardware/drivers/Vulkan) — somente leitura"
	@echo "  bootstrap          Instala tudo no .venv (detecta XPU/CPU automaticamente)"
	@echo "  bootstrap-xpu      Igual, forçando PyTorch XPU (Intel Arc)"
	@echo "  bootstrap-cpu      Igual, forçando PyTorch CPU"
	@echo "  bootstrap-minimal  Só o básico + pip install -e . (para testar com mock/hashing)"
	@echo "  doctor             llm-lab doctor (ambiente, modelos, dados e servidor LLM)"
	@echo "  download           Baixa modelo base, GGUF baseline e embeddings (uma vez)"
	@echo "  build-llama        Compila o llama.cpp com backend Vulkan em third_party/llama.cpp"
	@echo "  test               Roda a suíte de testes (pytest)"
	@echo ""
	@echo "Pipeline de dados:"
	@echo "  ingest             Extrai e limpa PDF/EPUB/TXT de data/raw"
	@echo "  prepare            Gera chunks e splits treino/validação/teste por documento"
	@echo "  index              Constrói o índice vetorial local (artifacts/index)"
	@echo "  generate-qa        Gera QA silver + exemplos SFT com o LLM local"
	@echo "  manual-qa          Imprime o modelo de QA manual (data/eval/manual_qa.example.jsonl)"
	@echo "  status             Mostra o estado de todas as etapas"
	@echo ""
	@echo "Treino e avaliação:"
	@echo "  train-domain       LoRA de domínio (continuação nos chunks de treino)"
	@echo "  merge-domain       Mescla o adaptador de domínio ao modelo base"
	@echo "  train-sft          LoRA SFT nos pares QA (parte de domain-merged, se existir)"
	@echo "  merge-sft          Mescla o adaptador SFT"
	@echo "  export-gguf        Converte para GGUF f16 e quantiza Q4_K_M"
	@echo "  benchmark-baseline Benchmark com o modelo baseline:  llm-lab benchmark --tag baseline"
	@echo "  benchmark-final    Benchmark com o modelo final:     llm-lab benchmark --tag final --compare baseline"
	@echo ""
	@echo "Serviços (rode em terminais separados):"
	@echo "  serve-baseline     Sobe o llama-server com o GGUF baseline (porta 8080)"
	@echo "  serve-final        Sobe o llama-server com o GGUF final (porta 8080)"
	@echo "  chat               Chat interativo no terminal com RAG"
	@echo "  web                Interface Web em http://127.0.0.1:8000"

check-env:
	bash scripts/00_check_env.sh

bootstrap:
	bash scripts/01_bootstrap.sh --auto

bootstrap-xpu:
	bash scripts/01_bootstrap.sh --xpu

bootstrap-cpu:
	bash scripts/01_bootstrap.sh --cpu

bootstrap-minimal:
	bash scripts/01_bootstrap.sh --minimal

doctor:
	$(LAB) doctor

download:
	$(LAB) download

ingest:
	$(LAB) ingest

prepare:
	$(LAB) prepare

index:
	$(LAB) index

generate-qa:
	$(LAB) generate-qa

status:
	$(LAB) status

manual-qa:
	$(LAB) manual-qa-template

build-llama:
	bash scripts/20_build_llama_cpp.sh

serve-baseline:
	bash scripts/30_serve_baseline.sh

serve-final:
	bash scripts/31_serve_final.sh

train-domain:
	$(LAB) train --stage domain

merge-domain:
	$(LAB) merge --stage domain --overwrite

train-sft:
	$(LAB) train --stage sft

merge-sft:
	$(LAB) merge --stage sft --overwrite

export-gguf:
	$(LAB) export-gguf

benchmark-baseline:
	$(LAB) benchmark --tag baseline

benchmark-final:
	$(LAB) benchmark --tag final --compare baseline

chat:
	$(LAB) chat

web:
	bash scripts/40_web.sh

test:
	$(LAB_PY) -m pytest -q
