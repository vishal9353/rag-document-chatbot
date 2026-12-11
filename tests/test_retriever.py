import pytest

from rag.hybrid_search import BM25Index, reciprocal_rank_fusion, tokenize
from rag.models import Chunk, RetrievalConfig
from rag.reranker import mmr
from rag.retriever import Retriever


def _ingest_all(pipeline, txt_bytes, docx_bytes, pdf_bytes):
    for name, data in [("policy.txt", txt_bytes), ("handbook.docx", docx_bytes), ("guide.pdf", pdf_bytes)]:
        assert pipeline.ingest_bytes(name, data).status == "added"


def _cfg(**kw) -> RetrievalConfig:
    base = dict(mode="hybrid", top_k=3, similarity_threshold=0.05, use_mmr=False)
    base.update(kw)
    return RetrievalConfig(**base)


# ------------------------------------------------------------------ pure functions
def test_rrf_rewards_items_ranked_well_in_both_lists():
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "a", "d"]], k=60)
    ids = [i for i, _ in fused]
    assert set(ids[:2]) == {"a", "b"} and ids[-1] in {"c", "d"}
    scores = dict(fused)
    assert scores["a"] == pytest.approx(1 / 61 + 1 / 62)


def test_rrf_item_in_one_list_still_included():
    ids = [i for i, _ in reciprocal_rank_fusion([["a"], ["b"]], k=60)]
    assert set(ids) == {"a", "b"}


def test_tokenizer_drops_stopwords_and_lowercases():
    assert tokenize("What IS the SEV1 policy?") == ["sev1", "policy"]


def _chunk(i, text):
    return Chunk(chunk_id=f"c{i}", doc_id="d", doc_name="d.txt", file_type="txt", chunk_index=i, text=text)


def test_bm25_finds_exact_term():
    index = BM25Index([_chunk(0, "alpha beta gamma"), _chunk(1, "error code E4021 appears here"), _chunk(2, "delta")])
    hits = index.search("E4021", 3)
    assert hits and hits[0][0].chunk_id == "c1"


def test_bm25_empty_query_or_corpus():
    assert BM25Index([]).search("anything", 3) == []
    assert BM25Index([_chunk(0, "hello world")]).search("the of", 3) == []


def test_mmr_prefers_diverse_second_pick():
    query = [1.0, 0.0]
    candidates = [[1.0, 0.0], [0.99, 0.14], [0.5, 0.87]]  # 1 is a near-duplicate of 0
    assert mmr(query, candidates, 2, lambda_=0.4) == [0, 2]  # variety weighted more
    assert mmr(query, candidates, 2, lambda_=1.0) == [0, 1]  # pure relevance


def test_mmr_handles_empty_and_large_k():
    assert mmr([1.0], [], 3) == []
    assert len(mmr([1.0, 0.0], [[1.0, 0.0]], 5)) == 1


# --------------------------------------------------------------- full retriever
def test_semantic_retrieval_returns_right_source(pipeline, txt_bytes, docx_bytes, pdf_bytes):
    _ingest_all(pipeline, txt_bytes, docx_bytes, pdf_bytes)
    results = pipeline.retrieve("How many days of annual leave do employees receive?", _cfg(mode="semantic"))
    assert results and results[0].chunk.doc_name == "handbook.docx"
    assert results[0].semantic_rank == 1 and results[0].rank == 1


def test_keyword_retrieval_finds_exact_term(pipeline, txt_bytes, docx_bytes, pdf_bytes):
    _ingest_all(pipeline, txt_bytes, docx_bytes, pdf_bytes)
    results = pipeline.retrieve("SEV1 incident", _cfg(mode="keyword"))
    assert results[0].chunk.doc_name == "guide.pdf"
    assert results[0].keyword_score and results[0].semantic_rank is None


def test_hybrid_sets_rrf_scores_and_source_metadata(pipeline, txt_bytes, docx_bytes, pdf_bytes):
    _ingest_all(pipeline, txt_bytes, docx_bytes, pdf_bytes)
    results = pipeline.retrieve("postmortem business days", _cfg(mode="hybrid"))
    top = results[0]
    assert top.rrf_score and top.chunk.doc_name == "guide.pdf" and top.chunk.page == 2
    assert top.chunk.citation_label == "guide.pdf, page 2"


def test_threshold_filters_irrelevant_chunks(pipeline, txt_bytes, docx_bytes, pdf_bytes):
    _ingest_all(pipeline, txt_bytes, docx_bytes, pdf_bytes)
    results = pipeline.retrieve("quantum chromodynamics neutrino", _cfg(similarity_threshold=0.3))
    assert results == []


def test_higher_threshold_returns_fewer_results(pipeline, txt_bytes, docx_bytes, pdf_bytes):
    _ingest_all(pipeline, txt_bytes, docx_bytes, pdf_bytes)
    loose = pipeline.retrieve("leave days policy", _cfg(similarity_threshold=0.0, top_k=10))
    strict = pipeline.retrieve("leave days policy", _cfg(similarity_threshold=0.5, top_k=10))
    assert len(strict) <= len(loose)


def test_top_k_is_respected(pipeline, txt_bytes, docx_bytes, pdf_bytes):
    _ingest_all(pipeline, txt_bytes, docx_bytes, pdf_bytes)
    assert len(pipeline.retrieve("days", _cfg(top_k=1, similarity_threshold=0.0))) == 1


def test_mmr_path_runs_and_returns_unique_chunks(pipeline, txt_bytes, docx_bytes, pdf_bytes):
    _ingest_all(pipeline, txt_bytes, docx_bytes, pdf_bytes)
    results = pipeline.retrieve("days policy employees", _cfg(use_mmr=True, top_k=3, similarity_threshold=0.0))
    ids = [r.chunk.chunk_id for r in results]
    assert len(ids) == len(set(ids))


def test_doc_scope_filter(pipeline, txt_bytes, docx_bytes, pdf_bytes):
    _ingest_all(pipeline, txt_bytes, docx_bytes, pdf_bytes)
    guide = next(d for d in pipeline.list_documents() if d.name == "guide.pdf")
    results = pipeline.retrieve("days", _cfg(similarity_threshold=0.0), doc_ids=[guide.doc_id])
    assert results and all(r.chunk.doc_name == "guide.pdf" for r in results)


def test_empty_store_and_blank_query(pipeline, store, embedder, settings):
    assert pipeline.retrieve("anything") == []
    retriever = Retriever(store, embedder, settings)
    assert retriever.retrieve("   ") == []


def test_bm25_index_refreshes_after_delete(pipeline, txt_bytes, docx_bytes, pdf_bytes):
    _ingest_all(pipeline, txt_bytes, docx_bytes, pdf_bytes)
    cfg = _cfg(mode="keyword")
    assert pipeline.retrieve("SEV1", cfg)
    guide = next(d for d in pipeline.list_documents() if d.name == "guide.pdf")
    pipeline.remove_document(guide.doc_id)
    assert pipeline.retrieve("SEV1", cfg) == []
