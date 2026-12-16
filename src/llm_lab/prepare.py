"""Camada 3: fragmentação (chunks), separação treino/validação/teste e datasets.

Entrada : data/processed/corpus.jsonl
Saída   : data/processed/chunks/{all,train,val,test}.jsonl
          data/processed/chunks/split_manifest.json
          data/processed/train/domain_{train,val}.jsonl
"""

from __future__ import annotations

import random
import re
from pathlib import Path
from typing import Any

from .config import Config
from .ingest import load_corpus
from .utils import now_iso, read_json, read_jsonl, write_json, write_jsonl


def chunk_text(text: str, chunk_size: int, chunk_overlap: int, min_chars: int) -> list[str]:
    """Divide o texto em janelas de ~chunk_size caracteres com sobreposição.

    Tenta cortar em fim de parágrafo, frase, linha ou espaço, nessa ordem,
    dentro da segunda metade da janela. Evita cortar no meio de palavras
    quando possível.
    """
    if chunk_size < 50:
        raise ValueError("chunk_size deve ser >= 50 caracteres.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap deve ser >= 0 e menor que chunk_size.")
    raw = str(text or "")
    if "\n" in raw:
        text = raw.strip()
    else:
        text = re.sub(r"\s+", " ", raw).strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text] if len(text) >= min_chars else []

    n = len(text)
    start = 0
    pieces: list[str] = []
    min_keep = max(chunk_size - chunk_overlap, chunk_size // 2)

    while start < n:
        hard_end = min(start + chunk_size, n)
        end = hard_end
        if hard_end < n:
            lo = start + min_keep
            window = text[lo:hard_end]
            cut: int | None = None
            # 1) fim de parágrafo
            idx = window.rfind("\n\n")
            if idx != -1:
                cut = lo + idx
            else:
                # 2) fim de frase
                matches = list(re.finditer(r"[.!?…](?=\s)", window))
                if matches:
                    cut = lo + matches[-1].end()
                else:
                    # 3) fim de linha
                    idx = window.rfind("\n")
                    if idx != -1:
                        cut = lo + idx
                    else:
                        # 4) último espaço
                        idx = window.rfind(" ")
                        if idx > 0:
                            cut = lo + idx
            if cut is not None and start < cut <= hard_end:
                end = cut
        piece = text[start:end].strip()
        if piece:
            pieces.append(piece)
        if end >= n:
            break
        next_start = max(end - chunk_overlap, start + 1)
        # não iniciar com espaços/quebras residuais
        while next_start < n and text[next_start] in " \n\t":
            next_start += 1
        if next_start <= start:
            next_start = end
        start = next_start

    filtered = [p for p in pieces if len(p) >= min_chars]
    if not filtered and pieces:
        # documento inteiro muito curto: mantém se tiver conteúdo útil
        joined = max(pieces, key=len)
        return [joined] if len(joined) >= 1 else []
    return filtered


def build_chunks(corpus: list[dict[str, Any]], cfg: Config) -> list[dict[str, Any]]:
    c_cfg = cfg.get("chunking")
    size = int(c_cfg.get("chunk_size", 900))
    overlap = int(c_cfg.get("chunk_overlap", 150))
    min_chars = int(c_cfg.get("min_chunk_chars", 100))
    counters: dict[str, int] = {}
    chunks: list[dict[str, Any]] = []
    for seg in corpus:
        pieces = chunk_text(seg["text"], size, overlap, min_chars)
        for piece in pieces:
            idx = counters.get(seg["doc_id"], 0)
            counters[seg["doc_id"]] = idx + 1
            chunks.append(
                {
                    "chunk_id": f"{seg['doc_id']}-c{idx:04d}",
                    "doc_id": seg["doc_id"],
                    "chunk_index": idx,
                    "source_path": seg["source_path"],
                    "source_type": seg["source_type"],
                    "title": seg["title"],
                    "segment": seg.get("segment"),
                    "page": seg.get("page"),
                    "text": piece,
                    "chars": len(piece),
                }
            )
    return chunks


def split_document_ids(doc_ids: list[str], test_ratio: float, val_ratio: float, seed: int) -> dict[str, list[str]]:
    """Separa IDs de documentos de forma determinística (sem embaralhar chunks)."""
    ids = sorted(set(doc_ids))
    n = len(ids)
    rng = random.Random(seed)
    rng.shuffle(ids)
    if n == 0:
        return {"train": [], "val": [], "test": []}
    if n == 1:
        return {"train": ids, "val": [], "test": []}
    if n == 2:
        return {"train": ids[:1], "val": [], "test": ids[1:]}
    n_test = max(1, round(n * test_ratio)) if test_ratio > 0 else 0
    n_val = max(1, round(n * val_ratio)) if (val_ratio > 0 and n >= 5) else 0
    while n - n_test - n_val < 1 and n_test > 0:
        n_test -= 1
    while n - n_test - n_val < 1 and n_val > 0:
        n_val -= 1
    test_ids = ids[:n_test]
    val_ids = ids[n_test : n_test + n_val]
    train_ids = ids[n_test + n_val :]
    return {"train": train_ids, "val": val_ids, "test": test_ids}


def prepare_datasets(cfg: Config) -> dict[str, Any]:
    """Gera chunks, splits e arquivos de treino de domínio; limpa derivados antigos."""
    corpus = load_corpus(cfg)
    if not corpus:
        raise RuntimeError("corpus.jsonl está vazio. Rode novamente a ingestão.")

    chunks = build_chunks(corpus, cfg)
    if not chunks:
        raise RuntimeError(
            "Nenhum chunk foi gerado. Verifique chunking.min_chunk_chars e o tamanho dos documentos."
        )

    chunk_cfg = cfg.get("chunking")
    split_cfg = cfg.get("split")
    seed = int(split_cfg.get("seed", 42))
    test_ratio = float(split_cfg.get("test_ratio", 0.2))
    val_ratio = float(split_cfg.get("val_ratio", 0.1))

    doc_ids = sorted({c["doc_id"] for c in chunks})
    titles = {c["doc_id"]: c["title"] for c in chunks}
    warnings: list[str] = []
    leakage_risk = False

    if len(doc_ids) >= 2:
        doc_split = split_document_ids(doc_ids, test_ratio, val_ratio, seed)
        assign = {doc_id: split for split, ids in doc_split.items() for doc_id in ids}
        for chunk in chunks:
            chunk["split"] = assign[chunk["doc_id"]]
        if not doc_split["val"]:
            warnings.append(
                "Sem split de validação (poucos documentos): o treino usará apenas o split train."
            )
    else:
        # Fallback didático: um único documento não permite split por documento.
        leakage_risk = True
        warnings.append(
            "Apenas 1 documento no corpus: o split foi feito por chunks. Há risco de vazamento "
            "(treino e teste compartilham o mesmo documento). Adicione mais documentos para um benchmark confiável."
        )
        rng = random.Random(seed)
        order = list(range(len(chunks)))
        rng.shuffle(order)
        m = len(order)
        n_test = max(1, round(m * test_ratio)) if (m >= 2 and test_ratio > 0) else 0
        n_val = max(1, round(m * val_ratio)) if (m >= 5 and val_ratio > 0) else 0
        while m - n_test - n_val < 1 and n_test > 0:
            n_test -= 1
        while m - n_test - n_val < 1 and n_val > 0:
            n_val -= 1
        test_idx = set(order[:n_test])
        val_idx = set(order[n_test : n_test + n_val])
        for i, chunk in enumerate(chunks):
            chunk["split"] = "test" if i in test_idx else ("val" if i in val_idx else "train")
        doc_split = {"train": doc_ids, "val": doc_ids if n_val else [], "test": doc_ids if n_test else []}

    splits: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for chunk in chunks:
        splits[chunk["split"]].append(chunk)

    if not splits["train"]:
        raise RuntimeError("O split de treino ficou vazio. Ajuste split.test_ratio/val_ratio.")
    if not splits["test"]:
        warnings.append("O split de teste ficou vazio; o benchmark dependerá de perguntas manuais.")

    chunks_dir = cfg.ensure_dir(str(cfg.cfg_path("paths.processed_dir") / "chunks"))
    write_jsonl(chunks_dir / "all.jsonl", chunks)
    for name in ("train", "val", "test"):
        write_jsonl(chunks_dir / f"{name}.jsonl", splits[name])

    # Datasets de treino de domínio (texto bruto dos chunks de treino/validação)
    train_dir = cfg.ensure_dir(str(cfg.cfg_path("paths.processed_dir") / "train"))
    write_jsonl(
        train_dir / "domain_train.jsonl",
        [{"chunk_id": c["chunk_id"], "doc_id": c["doc_id"], "title": c["title"], "text": c["text"]} for c in splits["train"]],
    )
    write_jsonl(
        train_dir / "domain_val.jsonl",
        [{"chunk_id": c["chunk_id"], "doc_id": c["doc_id"], "title": c["title"], "text": c["text"]} for c in splits["val"]],
    )

    # Derivados de QA/SFT ficam obsoletos a cada nova preparação.
    stale: list[Path] = []
    qa_dir = cfg.cfg_path("paths.processed_dir") / "qa"
    if qa_dir.exists():
        stale.extend(sorted(qa_dir.glob("*.jsonl")))
        stale.append(qa_dir / "summary.json")
    else:
        qa_dir.mkdir(parents=True, exist_ok=True)
    stale.extend([train_dir / "sft_train.jsonl", train_dir / "sft_val.jsonl"])
    removed: list[str] = []
    for path in stale:
        if path.exists():
            path.unlink()
            removed.append(path.relative_to(cfg.root).as_posix())

    manifest = {
        "generated_at": now_iso(),
        "seed": seed,
        "ratios": {"test": test_ratio, "val": val_ratio},
        "chunking": dict(chunk_cfg),
        "leakage_risk": leakage_risk,
        "warnings": warnings,
        "documents_total": len(doc_ids),
        "chunks_total": len(chunks),
        "documents_by_split": {
            split: [{"doc_id": d, "title": titles.get(d, d)} for d in ids] for split, ids in doc_split.items()
        },
        "chunks_by_split": {split: len(items) for split, items in splits.items()},
        "chars_by_split": {split: sum(c["chars"] for c in items) for split, items in splits.items()},
        "stale_derived_files_removed": removed,
    }
    write_json(chunks_dir / "split_manifest.json", manifest)
    return manifest


def load_chunks(cfg: Config, split: str | None = None) -> list[dict[str, Any]]:
    chunks_dir = cfg.cfg_path("paths.processed_dir") / "chunks"
    filename = "all.jsonl" if split in (None, "all") else f"{split}.jsonl"
    path = chunks_dir / filename
    if not path.exists():
        raise FileNotFoundError(
            f"Chunks não encontrados em {path}. Rode primeiro: llm-lab prepare"
        )
    return read_jsonl(path)


def load_split_manifest(cfg: Config) -> dict[str, Any]:
    path = cfg.cfg_path("paths.processed_dir") / "chunks" / "split_manifest.json"
    if not path.exists():
        raise FileNotFoundError(f"Manifesto de split não encontrado: {path}. Rode: llm-lab prepare")
    return read_json(path)
