"""Stage 3 - text cleaning, chunking and metadata attachment.

Why chunk? An embedding model squeezes a whole text into ONE vector. If you embed a
50-page PDF as one vector, that vector is a blurry average of everything. Small
chunks (~1000 characters) give each vector one focused meaning, so a question can
match the exact passage, and only a few chunks need to fit in the LLM's context.

Chunk size trade-off:  small = precise but may cut ideas in half;  large = more
context per chunk but blurrier vectors and more LLM context used.
Overlap trade-off: repeating the tail of one chunk at the head of the next stops a
sentence on a boundary from being lost; too much overlap wastes space and creates
near-duplicate results.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Optional

from langchain_text_splitters import RecursiveCharacterTextSplitter

from config.settings import Settings, get_settings
from rag.errors import EmptyDocumentError
from rag.models import Chunk, LoadedDocument, TextUnit

_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_SENTENCE_END = (".", "!", "?", ":", ";")


def clean_text(text: str, join_wrapped_lines: bool = False) -> str:
    """Normalise extracted text.

    join_wrapped_lines=True is used for PDFs, where a visual line break in the middle
    of a sentence is not a real paragraph break.
    """
    text = unicodedata.normalize("NFKC", text)  # also turns ligatures like 'ﬁ' into 'fi'
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _CONTROL_CHARS.sub("", text)
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # re-join words hyphenated across lines
    text = re.sub(r"[ \t ]+", " ", text)
    text = "\n".join(line.strip() for line in text.split("\n"))

    if join_wrapped_lines:
        lines = text.split("\n")
        merged: list[str] = []
        for line in lines:
            if merged and line and merged[-1] and not merged[-1].endswith(_SENTENCE_END):
                bullet = re.match(r"^([-*••]|\d+[.)])\s", line)
                if not bullet:
                    merged[-1] = f"{merged[-1]} {line}"
                    continue
            merged.append(line)
        text = "\n".join(merged)

    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _locator(doc: LoadedDocument, overlapping: list[TextUnit], page: Optional[int]) -> str:
    if doc.file_type == "pdf":
        return f"page {page}" if page is not None else ""
    if doc.file_type == "docx":
        starts = [u.para_start for u in overlapping if u.para_start is not None]
        ends = [u.para_end for u in overlapping if u.para_end is not None]
        if not starts:
            return ""
        lo, hi = min(starts), max(ends)
        return f"paragraph {lo}" if lo == hi else f"paragraphs {lo}-{hi}"
    starts = [u.line_start for u in overlapping if u.line_start is not None]
    ends = [u.line_end for u in overlapping if u.line_end is not None]
    if not starts:
        return ""
    lo, hi = min(starts), max(ends)
    return f"line {lo}" if lo == hi else f"lines {lo}-{hi}"


class DocumentChunker:
    def __init__(self, settings: Optional[Settings] = None):
        self.settings = settings or get_settings()
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
            add_start_index=True,
        )

    def _split_group(
        self, doc: LoadedDocument, units: list[TextUnit], page: Optional[int]
    ) -> list[tuple[str, Optional[int], str, Optional[str]]]:
        """Split one group of units. A PDF page is its own group so a chunk never
        crosses a page boundary and its page number is always exact."""
        join_lines = doc.file_type == "pdf"
        cleaned: list[tuple[TextUnit, str]] = []
        for unit in units:
            text = clean_text(unit.text, join_wrapped_lines=join_lines)
            if text:
                cleaned.append((unit, text))
        if not cleaned:
            return []

        # Build one string and remember which character range belongs to which unit.
        full_text = ""
        spans: list[tuple[int, int, TextUnit]] = []
        for unit, text in cleaned:
            if full_text:
                full_text += "\n\n"
            spans.append((len(full_text), len(full_text) + len(text), unit))
            full_text += text

        pieces = self._splitter.create_documents([full_text])
        results: list[tuple[str, Optional[int], str, Optional[str]]] = []
        for piece in pieces:
            text = piece.page_content.strip()
            if not text:
                continue
            start = int(piece.metadata.get("start_index", 0))
            end = start + len(piece.page_content)
            overlapping = [u for s, e, u in spans if s < end and e > start] or [spans[0][2]]
            results.append((text, page, _locator(doc, overlapping, page), overlapping[0].heading))
        return results

    def split(self, doc: LoadedDocument) -> list[Chunk]:
        raw: list[tuple[str, Optional[int], str, Optional[str]]] = []
        if doc.file_type == "pdf":
            for unit in doc.units:
                raw.extend(self._split_group(doc, [unit], unit.page))
        else:
            raw.extend(self._split_group(doc, doc.units, None))

        # Drop tiny fragments (page numbers, stray headers) unless that would drop everything.
        minimum = self.settings.min_chunk_chars
        kept = [r for r in raw if len(r[0]) >= minimum] or raw
        if not kept:
            raise EmptyDocumentError(f"'{doc.name}' has no usable text after cleaning.")

        return [
            Chunk(
                chunk_id=f"{doc.doc_id}:{index:04d}",
                doc_id=doc.doc_id,
                doc_name=doc.name,
                file_type=doc.file_type,
                chunk_index=index,
                text=text,
                page=page,
                locator=locator,
                heading=heading,
                size_bytes=doc.size_bytes,
                page_count=doc.page_count,
            )
            for index, (text, page, locator, heading) in enumerate(kept)
        ]
