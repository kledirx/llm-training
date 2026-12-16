"""Testes das funções de dados do treino (sem baixar modelo nem treinar)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from llm_lab.training import (
    TrainingError,
    _from_pretrained_dtype_kwargs,
    _resolve_device,
    _resolve_precision,
    encode_examples,
    load_training_examples,
    make_collator,
    merge_adapter,
    messages_to_text,
    resolve_base_model,
    train_lora,
)
from llm_lab.utils import write_jsonl


class FakeTokenizer:
    eos_token = "<|im_end|>"
    eos_token_id = 99
    pad_token_id = 0
    chat_template = "fake-template"

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        assert tokenize is False
        parts = [f"<|{m['role']}|>\n{m['content']}\n" for m in messages]
        if add_generation_prompt:
            parts.append("<|assistant|>\n")
        return "".join(parts)

    def encode(self, text, add_special_tokens=False, truncation=False, max_length=None):
        assert add_special_tokens is False
        ids = [(ord(ch) % 40) + 1 for ch in text]
        if truncation and max_length is not None:
            ids = ids[: int(max_length)]
        return ids


class NoTemplateTokenizer(FakeTokenizer):
    chat_template = None


def test_load_training_examples_validates_files_and_schema(tmp_path: Path) -> None:
    with pytest.raises(TrainingError, match="prepare"):
        load_training_examples(tmp_path / "nao_existe.jsonl", "domain")
    with pytest.raises(TrainingError, match="generate-qa"):
        load_training_examples(tmp_path / "nao_existe.jsonl", "sft")
    with pytest.raises(TrainingError, match="inválida"):
        load_training_examples(tmp_path / "x.jsonl", "outro")

    empty = tmp_path / "vazio.jsonl"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(TrainingError, match="vazio"):
        load_training_examples(empty, "domain")

    domain_ok = tmp_path / "domain.jsonl"
    write_jsonl(domain_ok, [{"chunk_id": "c1", "text": "Conteúdo do documento."}])
    assert load_training_examples(domain_ok, "domain")[0]["chunk_id"] == "c1"

    domain_bad = tmp_path / "domain_ruim.jsonl"
    write_jsonl(domain_bad, [{"chunk_id": "c1", "text": "   "}])
    with pytest.raises(TrainingError, match="'text'"):
        load_training_examples(domain_bad, "domain")

    sft_bad_role = tmp_path / "sft_ruim.jsonl"
    write_jsonl(sft_bad_role, [{"messages": [{"role": "user", "content": "oi"}]}])
    with pytest.raises(TrainingError, match="assistente"):
        load_training_examples(sft_bad_role, "sft")

    sft_bad_content = tmp_path / "sft_ruim2.jsonl"
    write_jsonl(
        sft_bad_content,
        [{"messages": [{"role": "user", "content": 123}, {"role": "assistant", "content": "ok"}]}],
    )
    with pytest.raises(TrainingError, match="mensagens inválidas"):
        load_training_examples(sft_bad_content, "sft")

    sft_ok = tmp_path / "sft_ok.jsonl"
    write_jsonl(
        sft_ok,
        [{"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}, {"role": "assistant", "content": "a"}]}],
    )
    assert len(load_training_examples(sft_ok, "sft")) == 1


def test_messages_to_text_requires_chat_template() -> None:
    messages = [{"role": "user", "content": "oi"}]
    text = messages_to_text(FakeTokenizer(), messages, add_generation_prompt=True)
    assert text.startswith("<|user|>") and text.endswith("<|assistant|>\n")
    with pytest.raises(TrainingError, match="chat_template"):
        messages_to_text(NoTemplateTokenizer(), messages, add_generation_prompt=True)


def test_encode_examples_domain_adds_eos_and_truncates() -> None:
    tokenizer = FakeTokenizer()
    examples = [{"text": "Olá mundo"}, {"text": "   "}, {"text": "abc"}]
    features, skipped = encode_examples(examples, tokenizer, "domain", max_len=200)
    assert skipped == 1 and len(features) == 2
    first = features[0]
    assert first["input_ids"] == first["labels"]
    assert first["input_ids"] == tokenizer.encode("Olá mundo<|im_end|>")
    features_trunc, _ = encode_examples(examples, tokenizer, "domain", max_len=4)
    assert all(len(f["input_ids"]) == 4 for f in features_trunc)


def test_encode_examples_sft_masks_prompt_and_keeps_answer() -> None:
    tokenizer = FakeTokenizer()
    messages = [
        {"role": "system", "content": "Você é um assistente."},
        {"role": "user", "content": "Pergunta?"},
        {"role": "assistant", "content": "Resposta."},
    ]
    features, skipped = encode_examples([{"messages": messages}], tokenizer, "sft", max_len=512)
    assert skipped == 0 and len(features) == 1
    feature = features[0]
    prompt_text = tokenizer.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
    prompt_len = len(tokenizer.encode(prompt_text))
    labels = feature["labels"]
    assert labels[:prompt_len] == [-100] * prompt_len
    assert len(labels) == len(feature["input_ids"]) > prompt_len
    assert all(label != -100 for label in labels[prompt_len:])
    # decodificando grosseiramente os tokens de resposta, o conteúdo do assistente está presente
    answer_part = feature["input_ids"][prompt_len:]
    assert answer_part == tokenizer.encode(tokenizer.apply_chat_template(messages, tokenize=False)[len(prompt_text):])

    # quando o truncamento corta toda a resposta, o exemplo é ignorado
    short, skipped_short = encode_examples([{"messages": messages}], tokenizer, "sft", max_len=3)
    assert short == [] and skipped_short == 1

    # último papel não-assistente é ignorado
    bad_last, skipped_bad = encode_examples(
        [{"messages": [{"role": "user", "content": "sem resposta"}]}], tokenizer, "sft", max_len=512
    )
    assert bad_last == [] and skipped_bad == 1


def test_resolve_base_model_prefers_domain_merged_for_sft(cfg, capsys) -> None:
    base_id = cfg.get("models.base_model_id")
    # sem nada local: usa id HF
    assert resolve_base_model(cfg, "domain") == base_id
    assert resolve_base_model(cfg, "sft") == base_id
    captured = capsys.readouterr().out
    assert "não encontrado" in captured

    base_dir = cfg.cfg_path("models.base_model_dir")
    base_dir.mkdir(parents=True, exist_ok=True)
    (base_dir / "config.json").write_text("{}", encoding="utf-8")
    assert resolve_base_model(cfg, "domain") == str(base_dir)

    domain_dir = cfg.cfg_path("models.domain_merged_dir")
    domain_dir.mkdir(parents=True, exist_ok=True)
    (domain_dir / "config.json").write_text("{}", encoding="utf-8")
    assert resolve_base_model(cfg, "sft") == str(domain_dir)
    assert resolve_base_model(cfg, "domain") == str(base_dir)


class FakeXPU:
    def __init__(self, available: bool, bf16: bool = True):
        self._available = available
        self._bf16 = bf16

    def is_available(self) -> bool:
        return self._available

    def is_bf16_supported(self) -> bool:
        return self._bf16


class FakeCuda:
    def __init__(self, available: bool):
        self._available = available

    def is_available(self) -> bool:
        return self._available

    def is_bf16_supported(self) -> bool:
        return False


def fake_torch(xpu_available: bool = False, cuda_available: bool = False) -> SimpleNamespace:
    return SimpleNamespace(xpu=FakeXPU(xpu_available), cuda=FakeCuda(cuda_available))


def test_resolve_device_and_precision(cfg) -> None:
    cfg.data["training"]["device"] = "auto"
    assert _resolve_device(cfg, fake_torch(xpu_available=True)) == "xpu"
    assert _resolve_device(cfg, fake_torch(cuda_available=True)) == "cuda"
    assert _resolve_device(cfg, fake_torch()) == "cpu"

    cfg.data["training"]["device"] = "xpu"
    with pytest.raises(TrainingError, match="torch.xpu.is_available"):
        _resolve_device(cfg, fake_torch())
    assert _resolve_device(cfg, fake_torch(xpu_available=True)) == "xpu"

    cfg.data["training"]["device"] = "cuda"
    with pytest.raises(TrainingError, match="CUDA"):
        _resolve_device(cfg, fake_torch())
    cfg.data["training"]["device"] = "invalido"
    with pytest.raises(TrainingError, match="inválido"):
        _resolve_device(cfg, fake_torch())

    # precisão
    cfg.data["training"]["precision"] = "auto"
    assert _resolve_precision(cfg, "cpu", fake_torch()) == "fp32"
    assert _resolve_precision(cfg, "cuda", fake_torch(cuda_available=True)) == "fp16"
    assert _resolve_precision(cfg, "xpu", fake_torch(xpu_available=True)) == "bf16"
    cfg.data["training"]["precision"] = "bf16"
    with pytest.raises(TrainingError, match="CPU"):
        _resolve_precision(cfg, "cpu", fake_torch())
    cfg.data["training"]["precision"] = "int8"
    with pytest.raises(TrainingError, match="precision"):
        _resolve_precision(cfg, "xpu", fake_torch(xpu_available=True))


def test_make_collator_pads_and_masks_labels() -> None:
    torch = pytest.importorskip("torch")
    collator = make_collator(torch, pad_token_id=7, pad_to_multiple_of=8)
    batch = collator(
        [
            {"input_ids": [1, 2, 3], "labels": [1, 2, 3]},
            {"input_ids": [4, 5], "labels": [-100, 5]},
        ]
    )
    assert batch["input_ids"].shape == (2, 8)
    assert batch["attention_mask"].tolist() == [[1, 1, 1, 0, 0, 0, 0, 0], [1, 1, 0, 0, 0, 0, 0, 0]]
    assert batch["labels"].tolist() == [[1, 2, 3, -100, -100, -100, -100, -100], [-100, 5, -100, -100, -100, -100, -100, -100]]
    assert batch["input_ids"][0, 3:].tolist() == [7, 7, 7, 7, 7]
    assert batch["input_ids"].dtype == torch.long


def test_from_pretrained_dtype_kwargs_adapts_to_transformers_version() -> None:
    class _PreNew:
        @classmethod
        def from_pretrained(cls, pretrained_model_name_or_path, *, dtype=None):
            return None

    class _PreOld:
        @classmethod
        def from_pretrained(cls, pretrained_model_name_or_path, *, torch_dtype=None):
            return None

    assert _from_pretrained_dtype_kwargs("bf16", SimpleNamespace(PreTrainedModel=_PreNew)) == {"dtype": "bf16"}
    assert _from_pretrained_dtype_kwargs("fp32", SimpleNamespace(PreTrainedModel=_PreOld)) == {"torch_dtype": "fp32"}
    assert _from_pretrained_dtype_kwargs("bf16", SimpleNamespace(__version__="5.27.1")) == {"dtype": "bf16"}
    assert _from_pretrained_dtype_kwargs("bf16", SimpleNamespace(__version__="4.44.2")) == {"torch_dtype": "bf16"}


def test_train_and_merge_validate_inputs_before_heavy_imports(cfg, tmp_path: Path) -> None:
    with pytest.raises(TrainingError, match="prepare"):
        train_lora(cfg, "domain")
    with pytest.raises(TrainingError, match="Adaptador não encontrado"):
        merge_adapter(cfg, tmp_path / "nao_existe", "base-id", tmp_path / "out")
