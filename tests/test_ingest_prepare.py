"""Testes de ingestão (TXT, PDF, EPUB), deduplicação e preparação de chunks/splits."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from llm_lab.ingest import (
    ExtractionError,
    discover_files,
    extract_epub,
    extract_pdf,
    ingest_documents,
    load_corpus,
    normalize_text,
    strip_repeated_pdf_headers_footers,
)
from llm_lab.prepare import build_chunks, load_chunks, prepare_datasets
from llm_lab.utils import read_json, read_jsonl, write_jsonl


def make_minimal_pdf(path: Path, text: str) -> None:
    """Gera um PDF 1.4 mínimo com uma página de texto (fonte Helvetica)."""
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode("latin-1")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    header = b"%PDF-1.4\n"
    body = b""
    offsets: list[int] = []
    for number, obj in enumerate(objects, start=1):
        offsets.append(len(header) + len(body))
        body += f"{number} 0 obj\n".encode() + obj + b"\nendobj\n"
    xref_offset = len(header) + len(body)
    xref = b"xref\n0 6\n0000000000 65535 f \n" + b"".join(
        f"{offset:010d} 00000 n \n".encode() for offset in offsets
    )
    trailer = (
        b"trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n"
        + str(xref_offset).encode()
        + b"\n%%EOF\n"
    )
    path.write_bytes(header + body + xref + trailer)


def make_minimal_epub(path: Path, title: str, chapter_text: str) -> None:
    from ebooklib import epub

    book = epub.EpubBook()
    book.set_identifier("teste-epub-001")
    book.set_title(title)
    book.set_language("pt")
    chapter = epub.EpubHtml(title="Capítulo 1", file_name="cap1.xhtml", lang="pt")
    chapter.content = (
        "<html><body><h1>Capítulo 1</h1>"
        f"<p>{chapter_text}</p>"
        "</body></html>"
    )
    book.add_item(chapter)
    book.toc = (chapter,)
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())
    book.spine = ["nav", chapter]
    epub.write_epub(str(path), book)


def test_normalize_text_fixes_hyphenation_and_control_chars() -> None:
    raw = "Palavra-\nseguinte  com   espaços\r\n\r\n\r\nfim\u00ad\x00"
    cleaned = normalize_text(raw)
    assert "palavraseguinte" in cleaned or "Palavraseguinte" in cleaned
    assert "  " not in cleaned
    assert "\u00ad" not in cleaned and "\x00" not in cleaned


def test_discover_files_ignores_readme_and_hidden(tmp_path: Path) -> None:
    (tmp_path / "README.txt").write_text("leia-me", encoding="utf-8")
    (tmp_path / ".oculto.txt").write_text("oculto", encoding="utf-8")
    (tmp_path / "documento.txt").write_text("conteudo valido", encoding="utf-8")
    found = discover_files(tmp_path, {".txt"})
    assert [p.name for p in found] == ["documento.txt"]


def test_strip_repeated_pdf_headers_footers_removes_running_chrome() -> None:
    pages = [
        "Manual Institucional\nConteúdo importante da página 1 sobre férias.\nPágina 1 — Uso Interno",
        "Manual Institucional\nConteúdo importante da página 2 sobre reembolso.\nPágina 2 — Uso Interno",
        "Manual Institucional\nConteúdo importante da página 3 sobre backup.\nPágina 3 — Uso Interno",
        "Manual Institucional\nConteúdo único da página 4.\nPágina 4 — Uso Interno",
    ]
    cleaned = strip_repeated_pdf_headers_footers(pages)
    assert all("Manual Institucional" not in p for p in cleaned)
    assert all("Uso Interno" not in p for p in cleaned)
    assert "férias" in cleaned[0] and "reembolso" in cleaned[1]
    # Com menos de 3 páginas não remove linhas para evitar falsos positivos.
    two_pages = pages[:2]
    assert strip_repeated_pdf_headers_footers(two_pages) == two_pages


def test_extract_pdf_and_epub(tmp_path: Path) -> None:
    pdf_path = tmp_path / "exemplo.pdf"
    make_minimal_pdf(
        pdf_path,
        "O procedimento de backup executa copias completas todos os domingos as 22 horas.",
    )
    title, segments = extract_pdf(pdf_path, min_chars=20)
    assert segments and segments[0]["page"] == 1
    assert "backup" in segments[0]["text"]
    assert title

    empty_pdf = tmp_path / "vazio.pdf"
    make_minimal_pdf(empty_pdf, "")
    with pytest.raises(ExtractionError, match="sem texto extraível"):
        extract_pdf(empty_pdf, min_chars=20)

    epub_path = tmp_path / "livro.epub"
    make_minimal_epub(
        epub_path,
        "Guia de Boas Práticas",
        "O guia de atendimento define que chamados críticos devem ser respondidos em até duas horas.",
    )
    title, segments = extract_epub(epub_path, min_chars=20)
    assert title == "Guia de Boas Práticas"
    assert any("duas horas" in seg["text"] for seg in segments)
    # O item de navegação (nav) não deve virar segmento de conteúdo.
    assert all("nav" not in seg["label"].lower() for seg in segments)


def test_ingest_documents_handles_formats_duplicates_and_errors(lab: Path, cfg) -> None:
    # PDF e EPUB válidos + duplicata + arquivo inválido
    make_minimal_pdf(
        lab / "data" / "raw" / "pdf" / "backup.pdf",
        "O procedimento de backup executa copias completas todos os domingos as 22 horas.",
    )
    make_minimal_epub(
        lab / "data" / "raw" / "epub" / "guia.epub",
        "Guia de Atendimento",
        "O guia de atendimento define que chamados criticos devem ser respondidos em ate duas horas.",
    )
    duplicate = lab / "data" / "raw" / "txt" / "copia_ferias.txt"
    duplicate.write_text(
        (lab / "data" / "raw" / "txt" / "politica_ferias.txt").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    (lab / "data" / "raw" / "pdf" / "corrompido.pdf").write_bytes(b"isto nao e um pdf")
    (lab / "data" / "raw" / "txt" / "vazio.txt").write_text("", encoding="utf-8")

    report, corpus = ingest_documents(cfg)
    types = {doc["source_type"] for doc in report.documents}
    assert types == {"txt", "pdf", "epub"}
    assert report.documents_ingested == 7  # 5 txt + 1 pdf + 1 epub (copia_ferias é duplicata)
    assert len(report.duplicates) == 1
    dup_paths = {dup["source_path"] for dup in report.duplicates}
    dup_targets = {dup["duplicate_of"] for dup in report.duplicates}
    combined = " ".join(dup_paths | dup_targets)
    assert "copia_ferias.txt" in combined and "politica_ferias.txt" in combined
    assert len(report.errors) == 2
    assert any("corrompido.pdf" in err["source_path"] for err in report.errors)
    assert any("vazio.txt" in err["source_path"] for err in report.errors)
    assert len(corpus) == report.segments > 0
    assert all(item["text"] and item["doc_id"] for item in corpus)

    processed = cfg.cfg_path("paths.processed_dir")
    manifest = read_json(processed / "ingest_manifest.json")
    assert manifest["documents_ingested"] == 7
    assert (processed / "corpus_meta.json").exists()
    assert len(load_corpus(cfg)) == len(corpus)


def test_ingest_without_files_has_helpful_error(cfg) -> None:
    # Remove os documentos de exemplo do fixture e tenta ingerir.
    for path in (cfg.cfg_path("paths.raw_dir")).rglob("*"):
        if path.is_file():
            path.unlink()
    with pytest.raises(FileNotFoundError, match="data/raw"):
        ingest_documents(cfg)


def test_prepare_datasets_creates_splits_and_cleans_stale_files(lab: Path, cfg) -> None:
    ingest_documents(cfg)
    qa_dir = cfg.cfg_path("paths.processed_dir") / "qa"
    qa_dir.mkdir(parents=True, exist_ok=True)
    (qa_dir / "train_pairs.jsonl").write_text('{"antigo": true}\n', encoding="utf-8")
    (qa_dir / "summary.json").write_text("{}\n", encoding="utf-8")
    train_dir = cfg.cfg_path("paths.processed_dir") / "train"
    train_dir.mkdir(parents=True, exist_ok=True)
    (train_dir / "sft_train.jsonl").write_text("{}\n", encoding="utf-8")

    manifest = prepare_datasets(cfg)
    assert manifest["documents_total"] == 5
    assert manifest["chunks_total"] == sum(manifest["chunks_by_split"].values())
    assert manifest["chunks_by_split"]["train"] >= 1
    assert manifest["chunks_by_split"]["test"] >= 1
    assert manifest["leakage_risk"] is False
    # documentos de treino e teste são disjuntos
    train_docs = {d["doc_id"] for d in manifest["documents_by_split"]["train"]}
    test_docs = {d["doc_id"] for d in manifest["documents_by_split"]["test"]}
    assert train_docs.isdisjoint(test_docs)
    assert not (qa_dir / "train_pairs.jsonl").exists()
    assert not (qa_dir / "summary.json").exists()
    assert not (train_dir / "sft_train.jsonl").exists()
    assert manifest["stale_derived_files_removed"]
    for name in ("all", "train", "val", "test"):
        assert (cfg.cfg_path("paths.processed_dir") / "chunks" / f"{name}.jsonl").exists()
    assert (train_dir / "domain_train.jsonl").exists()
    assert (train_dir / "domain_val.jsonl").exists()
    assert len(load_chunks(cfg, "all")) == manifest["chunks_total"]


def test_prepare_single_document_falls_back_to_chunk_split_with_warning(cfg) -> None:
    # Mantém apenas um documento no corpus antes de preparar.
    long_text = "Frase de teste com conteúdo suficiente para gerar chunks. " * 60
    raw = cfg.cfg_path("paths.raw_dir") / "txt"
    for path in raw.glob("*.txt"):
        path.unlink()
    (raw / "unico.txt").write_text(long_text, encoding="utf-8")
    report, _ = ingest_documents(cfg)
    assert report.documents_ingested == 1
    manifest = prepare_datasets(cfg)
    assert manifest["documents_total"] == 1
    assert manifest["leakage_risk"] is True
    assert any("vazamento" in w.lower() for w in manifest["warnings"])
    assert manifest["chunks_total"] > 1
    assert manifest["chunks_by_split"]["test"] >= 1


def test_build_chunks_assigns_sequential_ids_per_document(cfg) -> None:
    corpus = [
        {
            "doc_id": "doc-a",
            "source_path": "data/raw/txt/a.txt",
            "source_type": "txt",
            "title": "A",
            "segment": "texto completo",
            "page": None,
            "text": "Primeira frase com conteúdo relevante. " * 30,
        }
    ]
    chunks = build_chunks(corpus, cfg)
    assert len(chunks) >= 2
    assert [c["chunk_index"] for c in chunks] == list(range(len(chunks)))
    assert chunks[0]["chunk_id"] == "doc-a-c0000"
    assert chunks[1]["chunk_id"] == "doc-a-c0001"
    assert all(c["doc_id"] == "doc-a" for c in chunks)
