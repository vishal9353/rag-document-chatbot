from rag.document_loader import load_document
from rag.models import Chunk, LoadedDocument, TextUnit
from rag.text_splitter import DocumentChunker, clean_text


def test_clean_text_normalises():
    raw = "Hello\x00  world\r\n\r\n\r\n\r\nNext   para ﬁnal"
    cleaned = clean_text(raw)
    assert "\x00" not in cleaned
    assert "  " not in cleaned
    assert "\n\n\n" not in cleaned
    assert "final" in cleaned  # ligature expanded


def test_clean_text_joins_wrapped_lines_and_hyphens():
    raw = "This sentence is wrapped\nacross two lines and has a hy-\nphenated word."
    cleaned = clean_text(raw, join_wrapped_lines=True)
    assert "wrapped across two lines" in cleaned
    assert "hyphenated" in cleaned


def test_clean_text_keeps_bullets_on_their_own_line():
    raw = "Requirements:\n- first item\n- second item"
    assert clean_text(raw, join_wrapped_lines=True).count("\n") == 2


def test_chunks_respect_size_and_have_unique_ids(settings):
    text = "\n\n".join(f"Paragraph {i}. " + "word " * 40 for i in range(12))
    doc = load_document("long.txt", text.encode(), settings)
    chunks = DocumentChunker(settings).split(doc)
    assert len(chunks) > 3
    assert all(len(c.text) <= settings.chunk_size + 5 for c in chunks)
    assert len({c.chunk_id for c in chunks}) == len(chunks)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))


def test_overlap_repeats_text_between_neighbours(settings):
    sentences = " ".join(f"Sentence number {i} says something distinct." for i in range(60))
    doc = load_document("overlap.txt", sentences.encode(), settings)
    chunks = DocumentChunker(settings).split(doc)
    assert len(chunks) >= 2
    tail = chunks[0].text[-30:]
    assert any(word in chunks[1].text for word in tail.split() if len(word) > 5)


def test_pdf_chunks_never_cross_pages_and_keep_page_numbers(settings, pdf_bytes):
    chunks = DocumentChunker(settings).split(load_document("g.pdf", pdf_bytes, settings))
    assert [c.page for c in chunks] == [1, 2]
    assert chunks[0].citation_label == "g.pdf, page 1"
    assert "15 minutes" in chunks[0].text


def test_docx_chunks_have_paragraph_locator_and_no_page(settings, docx_bytes):
    chunks = DocumentChunker(settings).split(load_document("h.docx", docx_bytes, settings))
    assert all(c.page is None for c in chunks)
    assert chunks[0].locator.startswith("paragraph")
    assert "section:" in chunks[0].citation_label


def test_txt_chunks_have_line_locator(settings, txt_bytes):
    chunks = DocumentChunker(settings).split(load_document("p.txt", txt_bytes, settings))
    assert chunks[0].locator.startswith("line")
    assert chunks[0].citation_label.startswith("p.txt, line")


def test_metadata_round_trip():
    chunk = Chunk(
        chunk_id="d:0001", doc_id="d", doc_name="a.pdf", file_type="pdf", chunk_index=1,
        text="hello", page=4, locator="page 4",
    )
    again = Chunk.from_store("d:0001", "hello", chunk.to_metadata())
    assert again.page == 4 and again.citation_label == "a.pdf, page 4"
    no_page = Chunk(chunk_id="x", doc_id="d", doc_name="a.txt", file_type="txt", chunk_index=0, text="t")
    assert Chunk.from_store("x", "t", no_page.to_metadata()).page is None


def test_tiny_fragments_are_dropped_but_never_everything(settings):
    settings = settings.model_copy(update={"min_chunk_chars": 50})
    doc = LoadedDocument(
        doc_id="x", name="t.txt", file_type="txt", size_bytes=3,
        units=[TextUnit(text="tiny", line_start=1, line_end=1)],
    )
    assert len(DocumentChunker(settings).split(doc)) == 1
