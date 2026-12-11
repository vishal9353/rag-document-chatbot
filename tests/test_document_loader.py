import pytest

from rag.document_loader import load_document, sanitize_filename, validate_file
from rag.errors import (
    CorruptedDocumentError,
    EmptyDocumentError,
    FileTooLargeError,
    UnsupportedFileTypeError,
)


def test_txt_keeps_line_numbers(settings, txt_bytes):
    doc = load_document("policy.txt", txt_bytes, settings)
    assert doc.file_type == "txt"
    assert doc.units[0].line_start == 1
    assert doc.units[1].text.startswith("Employees may work remotely")
    assert doc.units[1].line_start == 3


def test_pdf_keeps_real_page_numbers(settings, pdf_bytes):
    doc = load_document("guide.pdf", pdf_bytes, settings)
    assert doc.file_type == "pdf"
    assert doc.page_count == 2
    assert [u.page for u in doc.units] == [1, 2]


def test_docx_has_paragraph_numbers_and_headings_but_no_pages(settings, docx_bytes):
    doc = load_document("handbook.docx", docx_bytes, settings)
    assert doc.file_type == "docx"
    assert doc.page_count is None
    assert all(u.page is None for u in doc.units)
    assert [u.para_start for u in doc.units] == [1, 2, 3, 4, 5]
    assert doc.units[1].heading == "Leave Policy"
    assert doc.units[4].heading == "Expenses"


def test_same_bytes_give_same_doc_id(settings, txt_bytes):
    a = load_document("a.txt", txt_bytes, settings)
    b = load_document("b.txt", txt_bytes, settings)
    assert a.doc_id == b.doc_id


def test_unsupported_extension(settings):
    with pytest.raises(UnsupportedFileTypeError):
        load_document("notes.exe", b"data", settings)


def test_empty_file(settings):
    with pytest.raises(EmptyDocumentError):
        load_document("empty.txt", b"", settings)


def test_whitespace_only_txt(settings):
    with pytest.raises(EmptyDocumentError):
        load_document("blank.txt", b"   \n\n  \n", settings)


def test_file_too_large(settings):
    small = settings.model_copy(update={"max_file_size_mb": 1})
    with pytest.raises(FileTooLargeError):
        load_document("big.txt", b"x" * (1024 * 1024 + 1), small)


def test_corrupted_pdf(settings):
    with pytest.raises(CorruptedDocumentError):
        load_document("broken.pdf", b"this is definitely not a pdf", settings)


def test_corrupted_docx(settings):
    with pytest.raises(CorruptedDocumentError):
        load_document("broken.docx", b"PK not really a zip", settings)


def test_binary_file_named_txt(settings):
    with pytest.raises(CorruptedDocumentError):
        load_document("image.txt", b"\x89PNG\r\n\x1a\n\x00\x00\x00binary", settings)


def test_cp1252_text_is_decoded(settings):
    doc = load_document("cafe.txt", "Café menu – prices".encode("cp1252"), settings)
    assert "Café" in doc.units[0].text


def test_sanitize_filename_blocks_paths():
    assert sanitize_filename("../../etc/passwd.txt") == "passwd.txt"
    assert sanitize_filename("C:\\Users\\me\\report.pdf") == "report.pdf"


def test_validate_returns_type(settings):
    assert validate_file("A.PDF", 10, settings) == "pdf"
