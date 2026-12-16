"""Treino de domínio e fine-tuning com LoRA (PyTorch XPU/CPU + PEFT) e exportação GGUF."""

from __future__ import annotations

import inspect
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from .config import Config, ConfigError
from .utils import now_iso, read_jsonl, write_json


class TrainingError(RuntimeError):
    """Erro de configuração/execução do treino, merge ou exportação."""


# ---------------------------------------------------------------------------
# Funções puras de dados (testáveis sem torch/transformers)
# ---------------------------------------------------------------------------
def load_training_examples(dataset_path: Path, stage: str) -> list[dict[str, Any]]:
    if stage not in {"domain", "sft"}:
        raise TrainingError(f"Etapa inválida: {stage!r}. Use 'domain' ou 'sft'.")
    hint = "Rode llm-lab prepare" if stage == "domain" else "Rode llm-lab generate-qa"
    if not dataset_path.exists():
        raise TrainingError(f"Dataset não encontrado: {dataset_path}. {hint}.")
    try:
        records = read_jsonl(dataset_path)
    except ValueError as exc:
        raise TrainingError(str(exc)) from exc
    if not records:
        raise TrainingError(f"Dataset vazio: {dataset_path}. {hint}.")
    for i, rec in enumerate(records[:50], start=1):
        if stage == "domain":
            if not isinstance(rec.get("text"), str) or not rec["text"].strip():
                raise TrainingError(f"Registro {i} de {dataset_path} sem campo 'text'.")
        else:
            messages = rec.get("messages")
            if not isinstance(messages, list) or not messages:
                raise TrainingError(f"Registro {i} de {dataset_path} sem 'messages'.")
            if any(
                not isinstance(m, dict)
                or m.get("role") not in {"system", "user", "assistant"}
                or not isinstance(m.get("content"), str)
                for m in messages
            ):
                raise TrainingError(f"Registro {i} de {dataset_path} tem mensagens inválidas.")
            if messages[-1].get("role") != "assistant":
                raise TrainingError(
                    f"Registro {i} de {dataset_path}: a última mensagem deve ser do assistente."
                )
    return records


def _encode(tokenizer: Any, text: str, max_len: int | None = None) -> list[int]:
    kwargs: dict[str, Any] = {"add_special_tokens": False}
    if max_len is not None:
        kwargs.update({"truncation": True, "max_length": int(max_len)})
    ids = tokenizer.encode(text, **kwargs)
    return [int(x) for x in ids]


def messages_to_text(tokenizer: Any, messages: list[dict[str, str]], add_generation_prompt: bool) -> str:
    """Aplica o chat template do modelo base (Qwen2.5, por padrão)."""
    if getattr(tokenizer, "chat_template", None) in (None, ""):
        raise TrainingError(
            "O tokenizer do modelo base não possui chat_template. Use um modelo Instruct/Chat "
            "(ex.: Qwen/Qwen2.5-1.5B-Instruct)."
        )
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=add_generation_prompt
    )
    if not isinstance(text, str):
        raise TrainingError("apply_chat_template(tokenize=False) não retornou texto.")
    return text


def encode_examples(
    examples: list[dict[str, Any]], tokenizer: Any, stage: str, max_len: int
) -> tuple[list[dict[str, list[int]]], int]:
    """Transforma exemplos em input_ids/labels, mascarando o prompt no SFT.

    Retorna (features, quantidade_ignorada). No SFT, os tokens do system+user
    (incluindo o prompt de geração do assistente) recebem label -100; o loss
    é calculado apenas na resposta do assistente.
    """
    features: list[dict[str, list[int]]] = []
    skipped = 0
    eos = getattr(tokenizer, "eos_token", None) or ""
    for example in examples:
        if stage == "domain":
            text = str(example.get("text", "")).strip()
            if not text:
                skipped += 1
                continue
            if eos and not text.endswith(eos):
                text += eos
            ids = _encode(tokenizer, text, max_len)
            if not ids:
                skipped += 1
                continue
            features.append({"input_ids": ids, "labels": list(ids)})
            continue

        messages = example.get("messages") or []
        if not messages or messages[-1].get("role") != "assistant":
            skipped += 1
            continue
        full_text = messages_to_text(tokenizer, messages, add_generation_prompt=False)
        prompt_text = messages_to_text(tokenizer, messages[:-1], add_generation_prompt=True)
        full_ids = _encode(tokenizer, full_text, max_len)
        prompt_ids = _encode(tokenizer, prompt_text, max_len)
        common = 0
        for a, b in zip(prompt_ids, full_ids):
            if a != b:
                break
            common += 1
        # Se o template não tiver prefixo comum, não dá para mascarar com segurança.
        if common == 0 or common >= len(full_ids):
            skipped += 1
            continue
        labels = [-100] * common + list(full_ids[common:])
        features.append({"input_ids": full_ids, "labels": labels})
    return features, skipped


def _from_pretrained_dtype_kwargs(dtype: Any, transformers_mod: Any = None) -> dict[str, Any]:
    """Escolhe `dtype=` (transformers >= 4.56 / 5.x) ou `torch_dtype=` (4.44–4.55)."""
    if transformers_mod is not None:
        pre_cls = getattr(transformers_mod, "PreTrainedModel", None)
        if pre_cls is not None and hasattr(pre_cls, "from_pretrained"):
            try:
                params = inspect.signature(pre_cls.from_pretrained).parameters
                if "dtype" in params:
                    return {"dtype": dtype}
                if "torch_dtype" in params:
                    return {"torch_dtype": dtype}
            except (TypeError, ValueError):
                pass
        ver_str = str(getattr(transformers_mod, "__version__", "") or "")
        parts: list[int] = []
        for token in ver_str.split(".")[:2]:
            digits = "".join(ch for ch in token if ch.isdigit())
            if digits:
                parts.append(int(digits))
        if len(parts) >= 2 and tuple(parts[:2]) >= (4, 56):
            return {"dtype": dtype}
    return {"torch_dtype": dtype}


def _clean_output_dir(output_dir: Path, overwrite: bool, resume: bool = False) -> None:
    if output_dir.exists() and any(output_dir.iterdir()):
        if resume:
            return
        if not overwrite:
            raise TrainingError(
                f"O diretório de saída já existe e não está vazio: {output_dir}\n"
                "Use --overwrite para substituí-lo ou escolha outro --output."
            )
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)


def _resolve_device(cfg: Config, torch_mod: Any) -> str:
    requested = str(cfg.get("training.device", "auto")).strip().lower()
    xpu_ok = hasattr(torch_mod, "xpu") and torch_mod.xpu.is_available()
    cuda_ok = torch_mod.cuda.is_available()
    if requested == "auto":
        if xpu_ok:
            return "xpu"
        if cuda_ok:
            return "cuda"
        return "cpu"
    if requested == "xpu" and not xpu_ok:
        raise TrainingError(
            "training.device=xpu, mas torch.xpu.is_available() é False.\n"
            "Verifique driver Intel (intel-level-zero-gpu / xpu-smi), instale o PyTorch XPU "
            "(scripts/01_bootstrap.sh --xpu) e teste: python -c \"import torch; print(torch.xpu.is_available())\".\n"
            "Para treinar em CPU, use TRAIN_DEVICE=cpu."
        )
    if requested == "cuda" and not cuda_ok:
        raise TrainingError("training.device=cuda, mas CUDA não está disponível neste ambiente.")
    if requested not in {"cpu", "cuda", "xpu"}:
        raise TrainingError(f"training.device inválido: {requested!r}.")
    return requested


def _resolve_precision(cfg: Config, device: str, torch_mod: Any) -> str:
    requested = str(cfg.get("training.precision", "auto")).strip().lower()
    if requested == "auto":
        if device == "cpu":
            return "fp32"
        if device == "cuda":
            return "bf16" if torch_mod.cuda.is_bf16_supported() else "fp16"
        # XPU: Arc A-series suporta bf16; verifica quando a API existir
        is_bf16 = getattr(torch_mod.xpu, "is_bf16_supported", None)
        try:
            return "bf16" if (is_bf16 is None or is_bf16()) else "fp16"
        except Exception:
            return "bf16"
    if requested not in {"bf16", "fp16", "fp32"}:
        raise TrainingError("training.precision deve ser auto, bf16, fp16 ou fp32.")
    if device == "cpu" and requested != "fp32":
        raise TrainingError("Em CPU, use training.precision=fp32 (bf16/fp16 não são suportados).")
    return requested


def resolve_base_model(cfg: Config, stage: str) -> str:
    """Base local se baixada; para SFT, usa o modelo mesclado da etapa de domínio se existir."""
    base_dir = cfg.cfg_path("models.base_model_dir")
    base_id = str(cfg.get("models.base_model_id"))
    if stage == "sft":
        domain_dir = cfg.cfg_path("models.domain_merged_dir")
        if (domain_dir / "config.json").exists():
            return str(domain_dir)
        print(
            "[aviso] Modelo mesclado da etapa de domínio não encontrado em "
            f"{domain_dir}; o SFT partirá do modelo base {base_id}."
        )
    if (base_dir / "config.json").exists():
        return str(base_dir)
    print(f"[info] Modelo base local não encontrado em {base_dir}; usando o id Hugging Face '{base_id}'.")
    return base_id


def _stage_config(cfg: Config, stage: str, overrides: dict[str, Any] | None) -> dict[str, Any]:
    stage_cfg = dict(cfg.get(f"training.{stage}"))
    for key, value in (overrides or {}).items():
        if value is not None:
            stage_cfg[key] = value
    return stage_cfg


def _make_training_args(
    *,
    TrainingArguments: Any,
    output_dir: Path,
    stage_cfg: dict[str, Any],
    n_train: int,
    has_eval: bool,
    device: str,
    precision: str,
    gradient_checkpointing: bool,
    seed: int,
) -> Any:
    epochs = float(stage_cfg.get("num_train_epochs", 2))
    batch = int(stage_cfg.get("per_device_train_batch_size", 1))
    accum = int(stage_cfg.get("gradient_accumulation_steps", 8))
    total_steps = max(1, math.ceil(n_train * epochs / max(1, batch * accum)))
    warmup_steps = int(total_steps * float(stage_cfg.get("warmup_ratio", 0.03)))
    kwargs: dict[str, Any] = {
        "output_dir": str(output_dir),
        "num_train_epochs": epochs,
        "per_device_train_batch_size": batch,
        "per_device_eval_batch_size": int(stage_cfg.get("per_device_eval_batch_size", 1)),
        "gradient_accumulation_steps": accum,
        "learning_rate": float(stage_cfg.get("learning_rate", 5e-5)),
        "warmup_steps": warmup_steps,
        "lr_scheduler_type": str(stage_cfg.get("lr_scheduler_type", "cosine")),
        "logging_steps": int(stage_cfg.get("logging_steps", 5)),
        "logging_first_step": True,
        "save_strategy": str(stage_cfg.get("save_strategy", "epoch")),
        "save_total_limit": 2,
        "report_to": [],
        "remove_unused_columns": False,
        "label_names": ["labels"],
        "dataloader_num_workers": 0,
        "dataloader_pin_memory": False,
        "seed": seed,
        "data_seed": seed,
        "optim": "adamw_torch",
        "fp16": precision == "fp16",
        "bf16": precision == "bf16",
        "use_cpu": device == "cpu",
        "gradient_checkpointing": bool(gradient_checkpointing),
        "eval_strategy": "epoch" if has_eval else "no",
    }
    if gradient_checkpointing:
        kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}
    # Compatibilidade com transformers 4.x (onde o campo era evaluation_strategy)
    fields = getattr(TrainingArguments, "__dataclass_fields__", {})
    if "eval_strategy" not in fields and "evaluation_strategy" in fields:
        kwargs["evaluation_strategy"] = kwargs.pop("eval_strategy")
    if "warmup_steps" not in fields:
        kwargs.pop("warmup_steps", None)
    return TrainingArguments(**kwargs)


def _torch_dataset_class(torch_mod: Any) -> type:
    class _ListDataset(torch_mod.utils.data.Dataset):  # type: ignore[misc,name-defined]
        def __init__(self, items: list[dict[str, list[int]]]):
            self.items = items

        def __len__(self) -> int:
            return len(self.items)

        def __getitem__(self, idx: int) -> dict[str, list[int]]:
            return self.items[idx]

    return _ListDataset


def make_collator(torch_mod: Any, pad_token_id: int, pad_to_multiple_of: int | None = None) -> Any:
    """Collator com padding dinâmico; labels de padding = -100."""

    class CausalCollator:
        def __call__(self, features: list[dict[str, list[int]]]) -> dict[str, Any]:
            max_len = max(len(f["input_ids"]) for f in features)
            if pad_to_multiple_of and pad_to_multiple_of > 1:
                max_len = ((max_len + pad_to_multiple_of - 1) // pad_to_multiple_of) * pad_to_multiple_of
            input_ids = torch_mod.full((len(features), max_len), int(pad_token_id), dtype=torch_mod.long)
            attention_mask = torch_mod.zeros((len(features), max_len), dtype=torch_mod.long)
            labels = torch_mod.full((len(features), max_len), -100, dtype=torch_mod.long)
            for i, feat in enumerate(features):
                ids = torch_mod.tensor(feat["input_ids"], dtype=torch_mod.long)
                lab = torch_mod.tensor(feat["labels"], dtype=torch_mod.long)
                n = ids.shape[0]
                input_ids[i, :n] = ids
                attention_mask[i, :n] = 1
                labels[i, :n] = lab
            return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}

    return CausalCollator()


def train_lora(
    cfg: Config,
    stage: str,
    *,
    base_model: str | None = None,
    dataset_path: Path | None = None,
    val_dataset_path: Path | None = None,
    output_dir: Path | None = None,
    overwrite: bool = False,
    resume_from_checkpoint: str | None = None,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Treina um adaptador LoRA para 'domain' (texto) ou 'sft' (chat instrucional)."""
    if stage not in {"domain", "sft"}:
        raise TrainingError("stage deve ser 'domain' ou 'sft'.")
    backend = str(cfg.get("training.backend", "auto")).strip().lower()
    if backend == "mock":
        raise TrainingError("training.backend=mock não treina um modelo real; use 'peft' ou 'auto'.")
    if backend not in {"auto", "peft"}:
        raise TrainingError("training.backend inválido; use auto ou peft.")

    train_dir = cfg.cfg_path("paths.processed_dir") / "train"
    if stage == "domain":
        dataset = Path(dataset_path) if dataset_path else train_dir / "domain_train.jsonl"
        val_default = train_dir / "domain_val.jsonl"
        out_default = cfg.cfg_path("models.domain_adapter_dir")
    else:
        dataset = Path(dataset_path) if dataset_path else train_dir / "sft_train.jsonl"
        val_default = train_dir / "sft_val.jsonl"
        out_default = cfg.cfg_path("models.sft_adapter_dir")
    val_dataset = Path(val_dataset_path) if val_dataset_path else val_default
    out_dir = Path(output_dir) if output_dir else out_default
    dataset = dataset if dataset.is_absolute() else cfg.path(dataset)
    val_dataset = val_dataset if val_dataset.is_absolute() else cfg.path(val_dataset)
    out_dir = out_dir if out_dir.is_absolute() else cfg.path(out_dir)
    # Valida os dados ANTES de exigir/carregar bibliotecas pesadas ou baixar o modelo.
    train_examples = load_training_examples(dataset, stage)
    val_examples: list[dict[str, Any]] = []
    if val_dataset.exists():
        val_examples = load_training_examples(val_dataset, stage)

    try:
        import torch
        import transformers
        from peft import LoraConfig, get_peft_model
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            Trainer,
            TrainingArguments,
            set_seed,
        )
    except ImportError as exc:
        raise TrainingError(
            "Dependências de treino ausentes. Rode: bash scripts/01_bootstrap.sh --xpu (ou --cpu).\n"
            f"Detalhe: {exc}"
        ) from exc

    base = base_model or resolve_base_model(cfg, stage)

    _clean_output_dir(out_dir, overwrite=overwrite, resume=bool(resume_from_checkpoint))

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    seed = int(cfg.get("project.seed", 42))
    set_seed(seed)
    device = _resolve_device(cfg, torch)
    precision = _resolve_precision(cfg, device, torch)
    dtype = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[precision]
    stage_cfg = _stage_config(cfg, stage, overrides)
    max_len = int(stage_cfg.get("max_seq_length", 1024))
    grad_ckpt = bool(cfg.get("training.gradient_checkpointing", True)) and bool(
        stage_cfg.get("gradient_checkpointing", cfg.get("training.gradient_checkpointing", True))
    )
    if overrides and "gradient_checkpointing" in overrides:
        grad_ckpt = bool(overrides["gradient_checkpointing"])
    attn_impl = str(cfg.get("training.attn_implementation", "sdpa"))

    print(f"[treino] etapa={stage} | backend=peft | dispositivo={device} | precisão={precision}")
    print(f"[treino] base={base}")
    print(f"[treino] dataset={dataset}")
    try:
        tokenizer = AutoTokenizer.from_pretrained(base, trust_remote_code=False)
    except Exception as exc:
        raise TrainingError(
            f"Não foi possível carregar o tokenizer de '{base}': {exc}\n"
            "Baixe o modelo base (llm-lab download --base) ou verifique o caminho."
        ) from exc
    if tokenizer.pad_token is None:
        if tokenizer.eos_token is None:
            raise TrainingError("Tokenizer sem pad_token e sem eos_token; escolha outro modelo base.")
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    tokenizer.truncation_side = "right"

    train_features, skipped_train = encode_examples(train_examples, tokenizer, stage, max_len)
    if not train_features:
        raise TrainingError(
            "Nenhum exemplo utilizável após a tokenização. Verifique max_seq_length, o chat_template "
            "e o conteúdo do dataset."
        )
    val_features: list[dict[str, list[int]]] = []
    skipped_val = 0
    if val_examples:
        val_features, skipped_val = encode_examples(val_examples, tokenizer, stage, max_len)
    print(
        f"[treino] exemplos: treino={len(train_features)} (ignorados={skipped_train}) | "
        f"validação={len(val_features)} (ignorados={skipped_val}) | max_seq_length={max_len}"
    )

    print(f"[treino] carregando modelo base ({base})...")
    dtype_kwargs = _from_pretrained_dtype_kwargs(dtype, transformers)
    try:
        model = AutoModelForCausalLM.from_pretrained(
            base,
            attn_implementation=attn_impl,
            trust_remote_code=False,
            **dtype_kwargs,
        )
    except Exception as exc:
        raise TrainingError(
            f"Falha ao carregar o modelo base '{base}': {exc}\n"
            "Se for erro de memória, feche outros programas; se for de atenção, tente "
            "training.attn_implementation=eager. Você também pode reduzir max_seq_length."
        ) from exc
    model.config.use_cache = False
    if grad_ckpt:
        model.enable_input_require_grads()

    lora_cfg = cfg.get("training.lora")
    peft_config = LoraConfig(
        task_type="CAUSAL_LM",
        r=int(lora_cfg.get("r", 16)),
        lora_alpha=int(lora_cfg.get("alpha", 32)),
        lora_dropout=float(lora_cfg.get("dropout", 0.05)),
        target_modules=list(lora_cfg.get("target_modules")),
        bias="none",
    )
    model = get_peft_model(model, peft_config)
    if grad_ckpt:
        try:
            model.enable_input_require_grads()
        except Exception:
            pass
    try:
        trainable, total = model.get_nb_trainable_parameters()
    except Exception:
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
    print(f"[treino] parâmetros treináveis: {trainable:,} / {total:,} ({100 * trainable / max(1, total):.2f}%)")
    model.to(device)

    DatasetCls = _torch_dataset_class(torch)
    train_dataset = DatasetCls(train_features)
    eval_dataset = DatasetCls(val_features) if val_features else None
    collator = make_collator(torch, int(tokenizer.pad_token_id), pad_to_multiple_of=8)
    args = _make_training_args(
        TrainingArguments=TrainingArguments,
        output_dir=out_dir,
        stage_cfg=stage_cfg,
        n_train=len(train_features),
        has_eval=eval_dataset is not None,
        device=device,
        precision=precision,
        gradient_checkpointing=grad_ckpt,
        seed=seed,
    )
    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "args": args,
        "train_dataset": train_dataset,
        "eval_dataset": eval_dataset,
        "data_collator": collator,
    }
    if "processing_class" in inspect.signature(Trainer.__init__).parameters:
        trainer_kwargs["processing_class"] = tokenizer
    else:  # pragma: no cover - transformers 4.x
        trainer_kwargs["tokenizer"] = tokenizer
    trainer = Trainer(**trainer_kwargs)

    started = time.perf_counter()
    train_result = trainer.train(resume_from_checkpoint=resume_from_checkpoint)
    duration_s = time.perf_counter() - started
    metrics = dict(train_result.metrics)
    if eval_dataset is not None:
        eval_metrics = trainer.evaluate()
        metrics["eval"] = {k: float(v) for k, v in eval_metrics.items() if isinstance(v, (int, float))}
    trainer.save_state()
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)

    summary = {
        "generated_at": now_iso(),
        "stage": stage,
        "base_model": str(base),
        "dataset": str(dataset),
        "val_dataset": str(val_dataset) if val_features else None,
        "output_dir": str(out_dir),
        "backend": "peft",
        "device": device,
        "precision": precision,
        "attn_implementation": attn_impl,
        "gradient_checkpointing": grad_ckpt,
        "max_seq_length": max_len,
        "train_examples": len(train_features),
        "val_examples": len(val_features),
        "skipped_examples": {"train": skipped_train, "val": skipped_val},
        "trainable_parameters": int(trainable),
        "total_parameters": int(total),
        "training_config": stage_cfg,
        "lora": dict(lora_cfg),
        "metrics": metrics,
        "duration_s": round(duration_s, 2),
        "duration_min": round(duration_s / 60.0, 2),
    }
    write_json(out_dir / "training_summary.json", summary)
    print(f"[treino] concluído em {duration_s / 60.0:.1f} min. Adaptador salvo em {out_dir}")
    return summary


def merge_adapter(
    cfg: Config,
    adapter_dir: Path,
    base_model: str,
    output_dir: Path,
    *,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Mescla o adaptador LoRA ao modelo base em float32 (CPU) e salva um modelo HF completo."""
    adapter_dir = Path(adapter_dir)
    base_model = str(base_model)
    output_dir = Path(output_dir)
    if not (adapter_dir / "adapter_config.json").exists():
        raise TrainingError(f"Adaptador não encontrado em {adapter_dir} (falta adapter_config.json).")
    try:
        import torch
        import transformers
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise TrainingError(f"Dependências de merge ausentes: {exc}") from exc
    _clean_output_dir(output_dir, overwrite=overwrite)
    print(f"[merge] base={base_model} | adaptador={adapter_dir} | saída={output_dir}")
    try:
        tokenizer = AutoTokenizer.from_pretrained(str(adapter_dir), trust_remote_code=False)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=False)
    dtype_kwargs = _from_pretrained_dtype_kwargs(torch.float32, transformers)
    try:
        base = AutoModelForCausalLM.from_pretrained(
            base_model, trust_remote_code=False, **dtype_kwargs
        )
    except Exception as exc:
        raise TrainingError(f"Falha ao carregar o modelo base '{base_model}' para merge: {exc}") from exc
    try:
        peft_model = PeftModel.from_pretrained(base, str(adapter_dir))
        merged = peft_model.merge_and_unload()
    except Exception as exc:
        raise TrainingError(
            f"Falha ao mesclar o adaptador: {exc}\n"
            "Confira se o adaptador foi treinado sobre este mesmo modelo base."
        ) from exc
    merged.save_pretrained(str(output_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(output_dir))
    info = {
        "generated_at": now_iso(),
        "base_model": base_model,
        "adapter_dir": str(adapter_dir),
        "output_dir": str(output_dir),
        "dtype": "float32",
    }
    write_json(output_dir / "merge_info.json", info)
    print(f"[merge] modelo mesclado salvo em {output_dir}")
    return info


def _run_command(cmd: list[str], cwd: Path, description: str) -> None:
    print(f"[export] {description}...")
    proc = subprocess.run(cmd, cwd=str(cwd), text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if proc.returncode != 0:
        tail = "\n".join(proc.stdout.splitlines()[-25:])
        raise TrainingError(
            f"Falha em '{description}' (código {proc.returncode}).\nÚltimas linhas:\n{tail}"
        )


def llama_cpp_root(cfg: Config) -> Path:
    return cfg.root / "third_party" / "llama.cpp"


def export_gguf(
    cfg: Config,
    merged_model: Path,
    output_path: Path,
    quantization: str = "Q4_K_M",
    keep_f16: bool = False,
) -> dict[str, Any]:
    """Converte modelo HF mesclado para GGUF e quantiza (ex.: Q4_K_M) com llama.cpp."""
    merged_model = Path(merged_model)
    output_path = Path(output_path)
    if not (merged_model / "config.json").exists():
        raise TrainingError(f"Modelo mesclado inválido (sem config.json): {merged_model}")
    llama_root = llama_cpp_root(cfg)
    converter = llama_root / "convert_hf_to_gguf.py"
    if not converter.exists():
        raise TrainingError(
            f"llama.cpp não encontrado em {llama_root}.\n"
            "Rode primeiro: bash scripts/20_build_llama_cpp.sh (backend Vulkan para Arc A750)."
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    quant = str(quantization or "").strip()
    f16_path = output_path if quant.lower() in {"", "f16", "none"} else output_path.with_name(output_path.stem + ".f16.gguf")
    if output_path.exists():
        output_path.unlink()
    _run_command(
        [sys.executable, str(converter), str(merged_model), "--outfile", str(f16_path), "--outtype", "f16"],
        cwd=llama_root,
        description="conversão HF → GGUF f16",
    )
    if not f16_path.exists():
        raise TrainingError(f"Conversor não gerou o arquivo esperado: {f16_path}")
    if quant.lower() not in {"", "f16", "none"}:
        quantize_bin = llama_root / "build" / "bin" / "llama-quantize"
        if not quantize_bin.exists():
            raise TrainingError(
                f"Binário llama-quantize não encontrado em {quantize_bin}. "
                "Recompile com scripts/20_build_llama_cpp.sh."
            )
        _run_command(
            [str(quantize_bin), str(f16_path), str(output_path), quant],
            cwd=llama_root,
            description=f"quantização {quant}",
        )
        if not output_path.exists():
            raise TrainingError(f"llama-quantize não gerou {output_path}")
        if not keep_f16:
            f16_path.unlink(missing_ok=True)
    info = {
        "generated_at": now_iso(),
        "merged_model": str(merged_model),
        "output_path": str(output_path),
        "quantization": quant or "f16",
        "size_bytes": output_path.stat().st_size,
        "f16_kept": bool(keep_f16 and quant.lower() not in {"", "f16", "none"}),
    }
    write_json(cfg.cfg_path("paths.reports_dir") / "export_info.json", info)
    print(f"[export] GGUF pronto: {output_path} ({info['size_bytes'] / 1e9:.2f} GB)")
    return info
