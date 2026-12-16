"""Geração de dados (silver set) com o LLM local, dataset SFT e QA manual."""

from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Any, Callable

from .config import Config
from .constants import NO_ANSWER_TEXT
from .llm import BaseLLMClient
from .prepare import load_chunks
from .prompts import load_prompt, render_prompt
from .utils import now_iso, read_jsonl, write_json, write_jsonl


def parse_json_payload(text: str) -> Any:
    """Extrai o primeiro objeto/lista JSON válido de uma resposta de LLM."""
    raw = (text or "").strip()
    candidates: list[str] = []
    for fenced in re.findall(r"```(?:json)?\s*(.*?)```", raw, flags=re.S | re.I):
        candidates.append(fenced.strip())
    candidates.append(raw)
    decoder = json.JSONDecoder()
    for candidate in candidates:
        if not candidate:
            continue
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass
        for idx, ch in enumerate(candidate):
            if ch in "{[":
                try:
                    obj, _ = decoder.raw_decode(candidate[idx:])
                    return obj
                except json.JSONDecodeError:
                    continue
    raise ValueError("nenhum JSON válido encontrado na resposta do modelo")


def normalize_generated_items(payload: Any, limit: int) -> list[dict[str, str]]:
    """Aceita {'items': [...]}, {'questions': [...]} ou lista; valida pergunta/resposta."""
    raw_items: Any = payload
    if isinstance(payload, dict):
        raw_items = payload.get("items") or payload.get("questions") or payload.get("pairs") or []
        if isinstance(raw_items, dict):
            raw_items = [raw_items]
    if not isinstance(raw_items, list):
        return []
    items: list[dict[str, str]] = []
    for obj in raw_items:
        if not isinstance(obj, dict):
            continue
        question = " ".join(str(obj.get("question") or obj.get("pergunta") or "").split())
        answer = " ".join(str(obj.get("answer") or obj.get("resposta") or "").split())
        if len(question) < 8 or len(answer) < 2:
            continue
        if len(answer) > 1500:
            answer = answer[:1499].rsplit(" ", 1)[0] + "…"
        items.append({"question": question, "answer": answer})
        if len(items) >= limit:
            break
    return items


def _select_chunks(chunks: list[dict[str, Any]], limit: int, seed: int, salt: str) -> list[dict[str, Any]]:
    if limit <= 0 or len(chunks) <= limit:
        return list(chunks)
    rng = random.Random(f"{seed}-{salt}")
    indices = sorted(rng.sample(range(len(chunks)), limit))
    return [chunks[i] for i in indices]


def _generate_for_chunk(
    cfg: Config, llm: BaseLLMClient, chunk: dict[str, Any], n_questions: int
) -> list[dict[str, str]]:
    prompt = render_prompt(
        cfg,
        "prompts.generate_qa",
        n_questions=n_questions,
        language="português do Brasil",
        chunk_text=chunk["text"],
    )
    messages = [
        {"role": "system", "content": "Você gera pares de pergunta e resposta fielmente baseados no trecho fornecido."},
        {"role": "user", "content": prompt},
    ]
    last_error: Exception | None = None
    for _attempt in range(int(cfg.get("qa.max_retries", 1)) + 1):
        response = llm.generate(
            messages,
            task="generate_questions",
            temperature=float(cfg.get("qa.temperature", 0.2)),
            max_tokens=int(cfg.get("qa.max_tokens", 700)),
        )
        try:
            payload = parse_json_payload(response.text)
            items = normalize_generated_items(payload, n_questions)
            if items:
                return items
            last_error = ValueError("JSON válido, mas sem itens de pergunta/resposta utilizáveis")
        except ValueError as exc:
            last_error = exc
    raise ValueError(str(last_error) if last_error else "falha desconhecida")


def _domain_for_pair(pair: dict[str, Any], split: str, origin: str) -> dict[str, Any]:
    return {
        "qa_id": pair.get("qa_id") or f"manual-{split}-{pair.get('chunk_id', 'x')}",
        "question": pair["question"],
        "answer": pair["answer"],
        "source_doc_id": pair.get("source_doc_id"),
        "source_chunk_id": pair.get("source_chunk_id"),
        "source_title": pair.get("source_title"),
        "source_path": pair.get("source_path"),
        "split": split,
        "origin": origin,
        "unanswerable": bool(pair.get("unanswerable", False)),
    }


def _location(chunk: dict[str, Any]) -> str:
    loc = f"{chunk.get('title', 'documento')} — {chunk.get('source_path', '')}"
    if chunk.get("page"):
        loc += f", p. {chunk['page']}"
    elif chunk.get("segment"):
        loc += f", {chunk['segment']}"
    return loc


def _format_sft_context(chunks: list[dict[str, Any]]) -> str:
    blocks = []
    for idx, ch in enumerate(chunks, start=1):
        blocks.append(f"[S{idx}] Fonte: {_location(ch)}\n{ch['text']}")
    return "\n\n".join(blocks)


def _pick_other_chunks(
    pool: list[dict[str, Any]],
    *,
    exclude_chunk_id: str | None,
    exclude_doc_id: str | None,
    limit: int,
    rng: random.Random,
    require_different_doc: bool = False,
) -> list[dict[str, Any]]:
    """Seleciona trechos de outros documentos/chunks para compor distratores ou recusas."""
    if limit <= 0 or not pool:
        return []
    diff_doc = [
        c for c in pool if c.get("chunk_id") != exclude_chunk_id and (not exclude_doc_id or c.get("doc_id") != exclude_doc_id)
    ]
    if require_different_doc:
        candidates = diff_doc
    else:
        same_doc = [c for c in pool if c.get("chunk_id") != exclude_chunk_id and c not in diff_doc]
        candidates = diff_doc if len(diff_doc) >= limit else diff_doc + same_doc
    if len(candidates) <= limit:
        selected = list(candidates)
        rng.shuffle(selected)
        return selected
    return rng.sample(candidates, limit)


def _format_answer_with_citation(answer: str, sid: str) -> str:
    text = str(answer).strip()
    tag = f"[{sid}]"
    if tag not in text:
        text = f"{text} {tag}\n\nFontes: {tag}"
    elif "Fontes:" not in text:
        text += f"\n\nFontes: {tag}"
    return text


def build_sft_examples(cfg: Config, pairs_by_split: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Converte pares QA em exemplos de chat (system/user/assistant) para SFT.

    Inclui trechos distratores no contexto e exemplos negativos (recusa) com
    trechos de outros documentos para aproximar o treino da inferência RAG.
    """
    chunks = load_chunks(cfg, "all")
    by_id = {c["chunk_id"]: c for c in chunks}
    system_prompt = load_prompt(cfg, "prompts.system")
    train_dir = cfg.ensure_dir(str(cfg.cfg_path("paths.processed_dir") / "train"))
    seed = int(cfg.get("project.seed", 42))
    max_distractors = max(0, int(cfg.get("qa.sft_max_distractors", 2)))
    refusal_ratio = max(0.0, float(cfg.get("qa.sft_refusal_ratio", 0.15)))

    stats: dict[str, Any] = {"written": {}, "skipped": {}, "refusals": {}}
    for split, out_name in (("train", "sft_train.jsonl"), ("val", "sft_val.jsonl")):
        split_chunks = [c for c in chunks if c.get("split") == split] or chunks
        examples: list[dict[str, Any]] = []
        answerable_sources: list[tuple[dict[str, Any], dict[str, Any]]] = []
        skipped = 0
        explicit_refusals = 0

        for idx, pair in enumerate(pairs_by_split.get(split, [])):
            rng = random.Random(f"{seed}-sft-{split}-{pair.get('qa_id') or idx}")
            if pair.get("unanswerable"):
                ctx_chunks = _pick_other_chunks(
                    split_chunks,
                    exclude_chunk_id=pair.get("source_chunk_id"),
                    exclude_doc_id=pair.get("source_doc_id"),
                    limit=1 + max_distractors,
                    rng=rng,
                    require_different_doc=bool(pair.get("source_doc_id")),
                )
                if not ctx_chunks:
                    skipped += 1
                    continue
                user_content = render_prompt(
                    cfg, "prompts.user", context=_format_sft_context(ctx_chunks), question=pair["question"]
                )
                examples.append(
                    {
                        "qa_id": pair.get("qa_id"),
                        "chunk_id": None,
                        "unanswerable": True,
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_content},
                            {"role": "assistant", "content": NO_ANSWER_TEXT},
                        ],
                    }
                )
                explicit_refusals += 1
                continue

            chunk = by_id.get(str(pair.get("source_chunk_id") or ""))
            if chunk is None:
                skipped += 1
                continue
            distractors = _pick_other_chunks(
                split_chunks,
                exclude_chunk_id=chunk["chunk_id"],
                exclude_doc_id=chunk.get("doc_id"),
                limit=max_distractors,
                rng=rng,
            )
            ctx_chunks = [chunk, *distractors]
            rng.shuffle(ctx_chunks)
            gold_pos = ctx_chunks.index(chunk) + 1
            sid = f"S{gold_pos}"
            user_content = render_prompt(
                cfg, "prompts.user", context=_format_sft_context(ctx_chunks), question=pair["question"]
            )
            answer = _format_answer_with_citation(pair["answer"], sid)
            examples.append(
                {
                    "qa_id": pair.get("qa_id"),
                    "chunk_id": chunk["chunk_id"],
                    "unanswerable": False,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_content},
                        {"role": "assistant", "content": answer},
                    ],
                }
            )
            answerable_sources.append((pair, chunk))

        # Sintetiza exemplos de recusa usando apenas trechos de outros documentos.
        synthetic_refusals = 0
        target_refusals = round(len(answerable_sources) * refusal_ratio) if refusal_ratio > 0 else 0
        needed = max(0, target_refusals - explicit_refusals)
        if needed > 0 and answerable_sources:
            neg_rng = random.Random(f"{seed}-sft-neg-{split}")
            candidates = list(answerable_sources)
            neg_rng.shuffle(candidates)
            for pair, chunk in candidates:
                if synthetic_refusals >= needed:
                    break
                other_chunks = _pick_other_chunks(
                    split_chunks,
                    exclude_chunk_id=chunk["chunk_id"],
                    exclude_doc_id=chunk.get("doc_id"),
                    limit=1 + max_distractors,
                    rng=neg_rng,
                    require_different_doc=True,
                )
                if not other_chunks:
                    continue
                user_content = render_prompt(
                    cfg, "prompts.user", context=_format_sft_context(other_chunks), question=pair["question"]
                )
                examples.append(
                    {
                        "qa_id": f"{pair.get('qa_id') or 'qa'}-refusal",
                        "chunk_id": None,
                        "unanswerable": True,
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_content},
                            {"role": "assistant", "content": NO_ANSWER_TEXT},
                        ],
                    }
                )
                synthetic_refusals += 1

        if len(examples) > 1:
            random.Random(f"{seed}-sft-order-{split}").shuffle(examples)
        write_jsonl(train_dir / out_name, examples)
        stats["written"][split] = len(examples)
        stats["skipped"][split] = skipped
        stats["refusals"][split] = explicit_refusals + synthetic_refusals
    return stats


def generate_qa(
    cfg: Config,
    llm: BaseLLMClient,
    splits: tuple[str, ...] = ("train", "val", "test"),
    max_chunks_per_split: int | None = None,
    questions_per_chunk: int | None = None,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Gera pares pergunta/resposta para os splits a partir dos chunks (silver data)."""
    seed = int(cfg.get("project.seed", 42))
    max_chunks = int(cfg.get("qa.max_chunks_per_split", 150) if max_chunks_per_split is None else max_chunks_per_split)
    n_questions = int(cfg.get("qa.questions_per_chunk", 2) if questions_per_chunk is None else questions_per_chunk)
    if n_questions < 1:
        raise ValueError("questions_per_chunk deve ser >= 1.")
    qa_dir = cfg.ensure_dir(str(cfg.cfg_path("paths.processed_dir") / "qa"))
    all_chunks = load_chunks(cfg, "all")
    pairs_by_split: dict[str, list[dict[str, Any]]] = {}
    errors: list[dict[str, Any]] = []
    counts: dict[str, int] = {}

    for split in splits:
        selected = _select_chunks([c for c in all_chunks if c.get("split") == split], max_chunks, seed, split)
        pairs: list[dict[str, Any]] = []
        for idx, chunk in enumerate(selected, start=1):
            if progress:
                progress(f"[{split}] chunk {idx}/{len(selected)} ({chunk['chunk_id']})")
            try:
                items = _generate_for_chunk(cfg, llm, chunk, n_questions)
            except Exception as exc:  # erros de LLM/rede/parse não devem abortar todo o dataset
                errors.append({"split": split, "chunk_id": chunk["chunk_id"], "error": str(exc)})
                continue
            for j, item in enumerate(items, start=1):
                pair = _domain_for_pair(
                    {
                        "qa_id": f"silver-{split}-{chunk['chunk_id']}-{j}",
                        "question": item["question"],
                        "answer": item["answer"],
                        "source_doc_id": chunk["doc_id"],
                        "source_chunk_id": chunk["chunk_id"],
                        "source_title": chunk.get("title"),
                        "source_path": chunk.get("source_path"),
                    },
                    split,
                    origin=f"silver:{llm.backend}",
                )
                pair["source_type"] = chunk.get("source_type")
                pairs.append(pair)
        write_jsonl(qa_dir / f"{split}_pairs.jsonl", pairs)
        pairs_by_split[split] = pairs
        counts[split] = len(pairs)

    if sum(counts.values()) == 0:
        detail = errors[0]["error"] if errors else "nenhum chunk disponível nos splits solicitados"
        raise RuntimeError(
            "Nenhum par pergunta/resposta foi gerado. "
            f"Motivo provável: {detail}\nVerifique o servidor LLM e tente novamente."
        )

    sft_stats = build_sft_examples(cfg, pairs_by_split)
    summary = {
        "generated_at": now_iso(),
        "provider_backend": llm.backend,
        "provider_model": llm.model,
        "splits": list(splits),
        "max_chunks_per_split": max_chunks,
        "questions_per_chunk": n_questions,
        "pairs_by_split": counts,
        "errors_count": len(errors),
        "errors": errors[:50],
        "sft": sft_stats,
        "note": "Dados silver gerados automaticamente; para benchmark confiável, valide/crie um conjunto manual.",
    }
    write_json(qa_dir / "summary.json", summary)
    return summary


def load_generated_pairs(cfg: Config, split: str) -> list[dict[str, Any]]:
    path = cfg.cfg_path("paths.processed_dir") / "qa" / f"{split}_pairs.jsonl"
    if not path.exists():
        return []
    return read_jsonl(path)


def load_manual_qa(cfg: Config) -> tuple[list[dict[str, Any]], list[str]]:
    """Lê data/eval/manual_qa.jsonl (se existir), validando campos mínimos."""
    path = cfg.cfg_path("paths.eval_dir") / "manual_qa.jsonl"
    if not path.exists():
        return [], []
    try:
        records = read_jsonl(path, skip_comments=True)
    except (ValueError, FileNotFoundError) as exc:
        return [], [f"manual_qa.jsonl ignorado: {exc}"]
    items: list[dict[str, Any]] = []
    warnings: list[str] = []
    for lineno, rec in enumerate(records, start=1):
        question = " ".join(str(rec.get("question") or "").split())
        if len(question) < 5:
            warnings.append(f"manual_qa.jsonl registro {lineno}: 'question' ausente/curta; ignorado.")
            continue
        unanswerable = bool(rec.get("unanswerable", False))
        answer = " ".join(str(rec.get("answer") or "").split())
        if not unanswerable and not answer:
            warnings.append(
                f"manual_qa.jsonl registro {lineno}: 'answer' vazio; marque unanswerable=true ou preencha a resposta."
            )
            continue
        item = {
            "qa_id": str(rec.get("id") or rec.get("qa_id") or f"manual-{lineno:03d}"),
            "question": question,
            "answer": answer,
            "reference_answer": answer,
            "source_doc_id": rec.get("source_doc_id") or None,
            "source_chunk_id": rec.get("source_chunk_id") or None,
            "unanswerable": unanswerable,
            "origin": "manual",
            "split": "test",
        }
        if not unanswerable and not (item["source_doc_id"] or item["source_chunk_id"]):
            warnings.append(
                f"manual_qa.jsonl registro {lineno}: sem source_doc_id/source_chunk_id; "
                "métricas de recuperação/citação não serão calculadas para este item."
            )
        items.append(item)
    return items, warnings


def manual_qa_template() -> str:
    return (
        "# Copie este arquivo para data/eval/manual_qa.jsonl e substitua pelos seus pares.\n"
        "# Linhas iniciadas por # são ignoradas. Uma linha JSON por pergunta.\n"
        "# answerable: preencha answer e source_doc_id (veja data/processed/ingest_manifest.json).\n"
        '{"question": "Qual é o prazo definido no documento X?", "answer": "O prazo é de 30 dias.", '
        '"source_doc_id": "doc-x-1234abcd", "source_chunk_id": null, "unanswerable": false}\n'
        "# unanswerable: pergunta cuja resposta NÃO existe no corpus (testa a recusa).\n"
        '{"question": "Qual é a previsão do tempo em Marte para amanhã?", "answer": "", '
        '"source_doc_id": null, "source_chunk_id": null, "unanswerable": true}\n'
    )
