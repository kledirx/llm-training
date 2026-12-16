"""Camada 1→2: extração de PDF, EPUB e TXT, limpeza, deduplicação e corpus.

Entrada : data/raw/{pdf,epub,txt}/**.{pdf,epub,txt}
Saída   : data/processed/corpus.jsonl (segmentos por página/seção)
          data/processed/corpus_meta.json
          data/processed/ingest_manifest.json
"""

from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .config import Config
from .utils import now_iso, read_jsonl, sha256_file, slugify, write_json, write_jsonl

try:  # dependências opcionais em instalações mínimas
    from pypdf import PdfReader
except ImportError:  # pragma: no cover
    PdfReader = None  # type: ignore[assignment]
try:
    import ebooklib
    from ebooklib import epub
except ImportError:  # pragma: no cover
    ebooklib = None  # type: ignore[assignment]
    epub = None  # type: ignore[assignment]
try:
    from bs4 import BeautifulSoup
except ImportError:  # pragma: no cover
    BeautifulSoup = None  # type: ignore[assignment]

EXTENSION_TYPES = {".pdf": "pdf", ".epub": "epub", ".txt": "txt"}


class ExtractionError(RuntimeError):
    """Falha ao extrair texto de um documento específico."""


@dataclass
class IngestReport:
    generated_at: str
    files_seen: int = 0
    documents: list[dict[str, Any]] = field(default_factory=list)
    duplicates: list[dict[str, Any]] = field(default_factory=list)
    skipped_files: list[dict[str, Any]] = field(default_factory=list)
    errors: list[dict[str, Any]] = field(default_factory=list)
    segments: int = 0
    chars: int = 0

    @property
    def documents_ingested(self) -> int:
        return len(self.documents)

    def to_manifest(self) -> dict[str, Any]:
        by_type: dict[str, int] = {}
        for doc in self.documents:
            by_type[doc["source_type"]] = by_type.get(doc["source_type"], 0) + 1
        return {
            "generated_at": self.generated_at,
            "files_seen": self.files_seen,
            "documents_ingested": self.documents_ingested,
            "segments": self.segments,
            "chars": self.chars,
            "by_source_type": by_type,
            "documents": self.documents,
            "duplicates": self.duplicates,
            "skipped_files": self.skipped_files,
            "errors": self.errors,
        }


def normalize_text(text: str) -> str:
    """Normaliza Unicode/espaços e corrige hifenização de quebra de linha."""
    text = unicodedata.normalize("NFKC", str(text))
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\ufeff", "").replace("\u00ad", "")
    text = "".join(ch for ch in text if ch in "\n\t" or unicodedata.category(ch) not in {"Cc", "Cf"})
    # "palavra-\nseguinte" -> "palavraseguinte" (quebra tipográfica de linha)
    text = re.sub(r"(?<=[A-Za-zÀ-ÿ])-\n(?=[a-zà-ÿ])", "", text)
    text = re.sub(r"[ \t\f\v]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _fallback_title(path: Path) -> str:
    return re.sub(r"[_]+", " ", path.stem).strip() or path.name


def _line_signature(line: str) -> str:
    """Assinatura normalizada para comparar cabeçalhos/rodapés entre páginas."""
    clean = " ".join(line.strip().lower().split())
    return re.sub(r"\d+", "#", clean)


def strip_repeated_pdf_headers_footers(
    pages_texts: list[str],
    *,
    min_pages: int = 3,
    min_ratio: float = 0.6,
    max_line_chars: int = 120,
) -> list[str]:
    """Remove linhas de cabeçalho/rodapé repetidas nas bordas das páginas de um PDF."""
    split_pages = [[ln for ln in text.splitlines() if ln.strip()] for text in pages_texts]
    non_empty = [lines for lines in split_pages if lines]
    if len(non_empty) < min_pages:
        return list(pages_texts)

    threshold = max(min_pages, math.ceil(len(non_empty) * min_ratio))
    first_counts = Counter(
        _line_signature(lines[0]) for lines in non_empty if len(lines[0].strip()) <= max_line_chars
    )
    last_counts = Counter(
        _line_signature(lines[-1]) for lines in non_empty if len(lines[-1].strip()) <= max_line_chars
    )
    header_sigs = {sig for sig, count in first_counts.items() if sig and count >= threshold}
    footer_sigs = {sig for sig, count in last_counts.items() if sig and count >= threshold}
    if not header_sigs and not footer_sigs:
        return list(pages_texts)

    cleaned_pages: list[str] = []
    for lines in split_pages:
        if not lines:
            cleaned_pages.append("")
            continue
        cur = list(lines)
        if header_sigs and len(cur[0].strip()) <= max_line_chars and _line_signature(cur[0]) in header_sigs:
            cur = cur[1:]
        if cur and footer_sigs and len(cur[-1].strip()) <= max_line_chars and _line_signature(cur[-1]) in footer_sigs:
            cur = cur[:-1]
        cleaned_pages.append("\n".join(cur).strip())
    return cleaned_pages


def extract_pdf(
    path: Path,
    min_chars: int,
    *,
    strip_headers_footers: bool = True,
) -> tuple[str, list[dict[str, Any]]]:
    if PdfReader is None:
        raise ExtractionError("pypdf não está instalado. Rode: pip install -r requirements/base.txt")
    try:
        reader = PdfReader(str(path))
    except Exception as exc:
        raise ExtractionError(f"não foi possível abrir o PDF: {exc}") from exc
    if getattr(reader, "is_encrypted", False):
        try:
            decrypted = reader.decrypt("")
        except Exception:
            decrypted = 0
        if not decrypted:
            raise ExtractionError("PDF protegido por senha; remova a proteção antes de ingerir.")
    title = _fallback_title(path)
    try:
        meta_title = (reader.metadata or {}).get("/Title") if reader.metadata else None
        if meta_title and str(meta_title).strip():
            title = str(meta_title).strip()
    except Exception:
        pass

    raw_pages: list[tuple[int, str]] = []
    for number, page in enumerate(reader.pages, start=1):
        try:
            raw = page.extract_text() or ""
        except Exception:
            raw = ""
        raw_pages.append((number, normalize_text(raw)))

    page_texts = [text for _, text in raw_pages]
    if strip_headers_footers:
        page_texts = strip_repeated_pdf_headers_footers(page_texts)

    segments: list[dict[str, Any]] = []
    total_pages = len(raw_pages)
    for (number, _raw), cleaned in zip(raw_pages, page_texts):
        if len(cleaned) >= min_chars:
            segments.append({"label": f"página {number}", "page": number, "text": cleaned})
    if not segments:
        raise ExtractionError(
            f"PDF sem texto extraível em {total_pages} página(s). Provavelmente é digitalizado "
            "(imagem). Aplique OCR antes, por exemplo: ocrmypdf entrada.pdf saida.pdf"
        )
    return title, segments


def extract_epub(path: Path, min_chars: int) -> tuple[str, list[dict[str, Any]]]:
    if epub is None or ebooklib is None or BeautifulSoup is None:
        raise ExtractionError(
            "ebooklib/beautifulsoup4 não instalados. Rode: pip install -r requirements/base.txt"
        )
    try:
        book = epub.read_epub(str(path), options={"ignore_ncx": True})
    except Exception as exc:
        raise ExtractionError(f"não foi possível abrir o EPUB: {exc}") from exc
    title = _fallback_title(path)
    try:
        meta_titles = book.get_metadata("DC", "title")
        if meta_titles and meta_titles[0][0]:
            title = str(meta_titles[0][0]).strip()
    except Exception:
        pass

    segments: list[dict[str, Any]] = []
    for idx, item in enumerate(book.get_items(), start=1):
        if item.get_type() != ebooklib.ITEM_DOCUMENT:
            continue
        name = item.get_name() or f"item-{idx}"
        if "nav" in name.lower() or "toc" in name.lower():
            continue
        try:
            raw_bytes = item.get_content()
            content = raw_bytes.decode("utf-8", errors="replace") if isinstance(raw_bytes, bytes) else str(raw_bytes)
            soup = BeautifulSoup(content, "html.parser")
        except Exception:
            continue
        heading = soup.find(["h1", "h2", "h3"])
        label = " ".join(heading.get_text(" ", strip=True).split()) if heading else Path(name).stem
        for tag in soup(["script", "style", "noscript"]):
            tag.decompose()
        cleaned = normalize_text(soup.get_text("\n"))
        if len(cleaned) >= min_chars:
            segments.append({"label": label or f"seção {idx}", "page": None, "text": cleaned})
    if not segments:
        raise ExtractionError("EPUB sem seções de texto extraíveis.")
    return title, segments


def _decode_txt(data: bytes) -> str:
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16", errors="replace")
    for encoding in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def extract_txt(path: Path, min_chars: int) -> tuple[str, list[dict[str, Any]]]:
    try:
        raw = path.read_bytes()
    except Exception as exc:
        raise ExtractionError(f"não foi possível ler o TXT: {exc}") from exc
    cleaned = normalize_text(_decode_txt(raw))
    if len(cleaned) < min_chars:
        raise ExtractionError(f"TXT vazio ou muito curto ({len(cleaned)} caracteres).")
    title = _fallback_title(path)
    lines = [line.strip() for line in cleaned.splitlines() if line.strip()]
    # Se a primeira linha parecer um título curto, use-o como título legível do documento.
    if lines and len(lines[0]) <= 120 and not lines[0].endswith((".", "!", "?")):
        title = lines[0]
    return title, [{"label": "texto completo", "page": None, "text": cleaned}]


_EXTRACTORS = {"pdf": extract_pdf, "epub": extract_epub, "txt": extract_txt}


def discover_files(raw_dir: Path, extensions: set[str]) -> list[Path]:
    """Lista arquivos suportados, ignorando ocultos, READMEs e symlinks."""
    if not raw_dir.exists():
        return []
    files: list[Path] = []
    for path in sorted(raw_dir.rglob("*")):
        if path.is_symlink() or not path.is_file():
            continue
        if any(part.startswith(".") for part in path.relative_to(raw_dir).parts):
            continue
        if path.stem.lower() == "readme":
            continue
        if path.suffix.lower() in extensions:
            files.append(path)
    return files


def ingest_documents(cfg: Config) -> tuple[IngestReport, list[dict[str, Any]]]:
    """Executa a ingestão e grava corpus.jsonl, corpus_meta.json e manifesto."""
    ingest_cfg = cfg.get("ingest")
    raw_dir = cfg.cfg_path("paths.raw_dir")
    processed_dir = cfg.ensure_dir("paths.processed_dir")
    supported = {str(ext).lower() for ext in ingest_cfg.get("supported_extensions", EXTENSION_TYPES)}
    supported &= set(EXTENSION_TYPES)
    extensions = supported or set(EXTENSION_TYPES)
    min_chars = int(ingest_cfg.get("min_segment_chars", 20))
    max_bytes = int(ingest_cfg.get("max_file_mb", 300)) * 1024 * 1024
    strip_pdf_hf = bool(ingest_cfg.get("strip_pdf_headers_footers", True))

    files = discover_files(raw_dir, extensions)
    if not files:
        raise FileNotFoundError(
            f"Nenhum arquivo {', '.join(sorted(extensions))} encontrado em {raw_dir}.\n"
            "Coloque seus documentos em data/raw/pdf, data/raw/epub e data/raw/txt e rode novamente."
        )

    report = IngestReport(generated_at=now_iso())
    report.files_seen = len(files)
    corpus: list[dict[str, Any]] = []
    seen_hashes: dict[str, str] = {}

    for path in files:
        rel = path.relative_to(cfg.root).as_posix()
        ext = path.suffix.lower()
        source_type = EXTENSION_TYPES[ext]
        try:
            size = path.stat().st_size
        except OSError as exc:
            report.errors.append({"source_path": rel, "error": f"stat falhou: {exc}"})
            continue
        if size == 0:
            report.errors.append({"source_path": rel, "error": "arquivo vazio (0 bytes)."})
            continue
        if size > max_bytes:
            report.errors.append(
                {"source_path": rel, "error": f"arquivo maior que o limite de {ingest_cfg.get('max_file_mb', 300)} MB."}
            )
            continue
        try:
            file_hash = sha256_file(path)
        except OSError as exc:
            report.errors.append({"source_path": rel, "error": f"não foi possível calcular hash: {exc}"})
            continue
        if file_hash in seen_hashes:
            report.duplicates.append(
                {"source_path": rel, "duplicate_of": seen_hashes[file_hash], "sha256": file_hash}
            )
            continue
        seen_hashes[file_hash] = rel

        try:
            if source_type == "pdf":
                title, segments = extract_pdf(path, min_chars, strip_headers_footers=strip_pdf_hf)
            else:
                title, segments = _EXTRACTORS[source_type](path, min_chars)
        except ExtractionError as exc:
            report.errors.append({"source_path": rel, "error": str(exc)})
            continue
        except Exception as exc:  # bibliotecas de terceiros podem lançar qualquer erro
            report.errors.append({"source_path": rel, "error": f"erro inesperado na extração: {exc!r}"})
            continue

        doc_digest = hashlib.sha1(rel.encode("utf-8")).hexdigest()[:8]
        doc_id = f"{slugify(path.stem, 40)}-{doc_digest}"
        doc_chars = 0
        doc_segments = 0
        for seg_index, seg in enumerate(segments):
            text = seg["text"]
            corpus.append(
                {
                    "doc_id": doc_id,
                    "source_path": rel,
                    "source_type": source_type,
                    "title": title,
                    "segment_index": seg_index,
                    "segment": seg.get("label", str(seg_index)),
                    "page": seg.get("page"),
                    "text": text,
                    "chars": len(text),
                    "file_hash": file_hash,
                }
            )
            doc_chars += len(text)
            doc_segments += 1
        report.documents.append(
            {
                "doc_id": doc_id,
                "title": title,
                "source_path": rel,
                "source_type": source_type,
                "segments": doc_segments,
                "chars": doc_chars,
                "file_hash": file_hash,
                "size_bytes": size,
            }
        )
        report.segments += doc_segments
        report.chars += doc_chars

    write_jsonl(processed_dir / "corpus.jsonl", corpus)
    write_json(processed_dir / "ingest_manifest.json", report.to_manifest())
    write_json(
        processed_dir / "corpus_meta.json",
        {
            "generated_at": report.generated_at,
            "documents": report.documents,
            "segments": report.segments,
            "chars": report.chars,
            "documents_ingested": report.documents_ingested,
            "duplicates": report.duplicates,
            "errors": report.errors,
        },
    )
    return report, corpus


def load_corpus(cfg: Config) -> list[dict[str, Any]]:
    path = cfg.cfg_path("paths.processed_dir") / "corpus.jsonl"
    if not path.exists():
        raise FileNotFoundError(
            f"Corpus não encontrado em {path}. Rode primeiro: llm-lab ingest"
        )
    return read_jsonl(path)
