"""Stage 2 - load PDF, DOCX and TXT files and extract text with source positions.

PDF  -> one TextUnit per page (real page numbers from PyMuPDF).
DOCX -> one TextUnit per paragraph / table row with a paragraph number and nearest
        heading. We do NOT invent page numbers: python-docx cannot know where Word
        will place page breaks.
TXT  -> one TextUnit per paragraph (blank-line separated) with line numbers.
"""

from __future__ import annotations

import hashlib
import io
from pathlib import Path
from typing import Optional

from config.settings import Settings, get_settings
from rag.errors import (
    CorruptedDocumentError,
    EmptyDocumentError,
    FileTooLargeError,
    UnsupportedFileTypeError,
)
from rag.models import LoadedDocument, TextUnit

try:  # PyMuPDF >= 1.24 exposes `pymupdf`; older versions expose `fitz`
    import pymupdf  # type: ignore
except ImportError:  # pragma: no cover
    import fitz as pymupdf  # type: ignore


def sanitize_filename(name: str) -> str:
    """Keep only the final path component (blocks '../../x' style names)."""
    cleaned = Path(str(name).replace("\\", "/")).name.strip()
    return cleaned or "unnamed"


def compute_doc_id(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:32]


def validate_file(name: str, size_bytes: int, settings: Optional[Settings] = None) -> str:
    """Check extension and size. Returns the file type without the dot ('pdf')."""
    settings = settings or get_settings()
    ext = Path(name).suffix.lower()
    if ext not in settings.allowed_extensions:
        allowed = ", ".join(settings.allowed_extensions)
        raise UnsupportedFileTypeError(
            f"'{name}' has an unsupported file type '{ext or 'none'}'. Allowed: {allowed}."
        )
    if size_bytes <= 0:
        raise EmptyDocumentError(f"'{name}' is empty (0 bytes).")
    if size_bytes > settings.max_file_size_bytes:
        mb = size_bytes / (1024 * 1024)
        raise FileTooLargeError(
            f"'{name}' is {mb:.1f} MB, above the {settings.max_file_size_mb} MB limit."
        )
    return ext.lstrip(".")


# --------------------------------------------------------------------------- PDF
def _load_pdf(name: str, data: bytes) -> tuple[list[TextUnit], int]:
    try:
        pdf = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:
        raise CorruptedDocumentError(f"'{name}' could not be opened as a PDF ({exc}).") from exc

    try:
        if getattr(pdf, "needs_pass", False):
            raise CorruptedDocumentError(f"'{name}' is password-protected and cannot be read.")
        units: list[TextUnit] = []
        page_count = pdf.page_count
        for index in range(page_count):
            try:
                text = pdf[index].get_text("text")
            except Exception as exc:
                raise CorruptedDocumentError(
                    f"'{name}' is damaged: page {index + 1} could not be read ({exc})."
                ) from exc
            if text and text.strip():
                units.append(TextUnit(text=text, page=index + 1))
    finally:
        pdf.close()

    if not units:
        raise EmptyDocumentError(
            f"'{name}' contains no extractable text. It may be a scanned PDF "
            "(images only); OCR is not supported."
        )
    return units, page_count


# -------------------------------------------------------------------------- DOCX
def _load_docx(name: str, data: bytes) -> list[TextUnit]:
    try:
        import docx
        from docx.table import Table
        from docx.text.paragraph import Paragraph
    except ImportError as exc:  # pragma: no cover
        raise CorruptedDocumentError("python-docx is not installed.") from exc

    try:
        document = docx.Document(io.BytesIO(data))
    except Exception as exc:
        raise CorruptedDocumentError(
            f"'{name}' could not be opened as a Word document ({type(exc).__name__})."
        ) from exc

    units: list[TextUnit] = []
    para_no = 0
    heading: Optional[str] = None

    def add(text: str) -> None:
        nonlocal para_no
        text = text.strip()
        if not text:
            return
        para_no += 1
        units.append(
            TextUnit(text=text, para_start=para_no, para_end=para_no, heading=heading)
        )

    try:
        for child in document.element.body.iterchildren():
            tag = child.tag.rsplit("}", 1)[-1]
            if tag == "p":
                paragraph = Paragraph(child, document)
                style_name = (paragraph.style.name if paragraph.style is not None else "") or ""
                text = paragraph.text.strip()
                if text and (style_name.startswith("Heading") or style_name == "Title"):
                    heading = text
                add(text)
            elif tag == "tbl":
                table = Table(child, document)
                for row in table.rows:
                    cells: list[str] = []
                    for cell in row.cells:
                        cell_text = cell.text.strip()
                        if cell_text and (not cells or cells[-1] != cell_text):
                            cells.append(cell_text)  # merged cells repeat; skip repeats
                    add(" | ".join(cells))
    except Exception as exc:
        raise CorruptedDocumentError(
            f"'{name}' is damaged and its text could not be read ({type(exc).__name__})."
        ) from exc

    if not units:
        raise EmptyDocumentError(f"'{name}' contains no text.")
    return units


# --------------------------------------------------------------------------- TXT
def _decode_text(name: str, data: bytes) -> str:
    if b"\x00" in data[:4096] and not data.startswith((b"\xff\xfe", b"\xfe\xff")):
        raise CorruptedDocumentError(f"'{name}' looks like a binary file, not plain text.")
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16")
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("latin-1", errors="replace")


def _load_txt(name: str, data: bytes) -> list[TextUnit]:
    text = _decode_text(name, data).replace("\r\n", "\n").replace("\r", "\n")
    units: list[TextUnit] = []
    buffer: list[str] = []
    start_line = 0

    def flush(end_line: int) -> None:
        if buffer:
            paragraph = "\n".join(buffer).strip()
            if paragraph:
                units.append(TextUnit(text=paragraph, line_start=start_line, line_end=end_line))
            buffer.clear()

    for line_no, line in enumerate(text.split("\n"), start=1):
        if line.strip():
            if not buffer:
                start_line = line_no
            buffer.append(line.rstrip())
        else:
            flush(line_no - 1)
    flush(len(text.split("\n")))

    if not units:
        raise EmptyDocumentError(f"'{name}' contains no text.")
    return units


# ----------------------------------------------------------------------- public API
def load_document(name: str, data: bytes, settings: Optional[Settings] = None) -> LoadedDocument:
    """Validate and extract a document from raw bytes. Raises DocumentLoadError subclasses."""
    settings = settings or get_settings()
    name = sanitize_filename(name)
    file_type = validate_file(name, len(data), settings)

    page_count: Optional[int] = None
    if file_type == "pdf":
        units, page_count = _load_pdf(name, data)
    elif file_type == "docx":
        units = _load_docx(name, data)
    else:
        units = _load_txt(name, data)

    return LoadedDocument(
        doc_id=compute_doc_id(data),
        name=name,
        file_type=file_type,  # type: ignore[arg-type]
        size_bytes=len(data),
        page_count=page_count,
        units=units,
    )


def load_path(path: str | Path, settings: Optional[Settings] = None) -> LoadedDocument:
    path = Path(path)
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise CorruptedDocumentError(f"'{path.name}' could not be read from disk ({exc}).") from exc
    return load_document(path.name, data, settings)
