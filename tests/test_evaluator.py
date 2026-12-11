from evaluation.evaluator import (
    EvalQuestion,
    RAGEvaluator,
    groundedness,
    load_questions,
    summarise,
    to_markdown,
)
from config.settings import BASE_DIR
from rag.models import RetrievalConfig
from rag.prompt_templates import NO_ANSWER_MESSAGE


def _cfg():
    return RetrievalConfig(top_k=3, similarity_threshold=0.05, use_mmr=False)


def test_sample_questions_file_is_valid():
    questions = load_questions(BASE_DIR / "evaluation" / "sample_questions.json")
    assert len(questions) >= 10
    assert any(not q.answerable for q in questions)
    assert all(q.expected_doc for q in questions if q.answerable)


def test_groundedness_overlap():
    assert groundedness("Employees get 24 days leave [1]", "Employees receive 24 days of paid leave") > 0.6
    assert groundedness("Quantum entanglement spaghetti", "Employees receive 24 days") == 0.0


def test_retrieval_only_metrics(pipeline, txt_bytes, pdf_bytes):
    pipeline.ingest_bytes("policy.txt", txt_bytes)
    pipeline.ingest_bytes("guide.pdf", pdf_bytes)
    questions = [
        EvalQuestion(id="a", question="How many days remotely per week?", expected_doc="policy.txt",
                     expected_keywords=["3 days"]),
        EvalQuestion(id="b", question="SEV1 response time?", expected_doc="guide.pdf",
                     expected_keywords=["15 minutes"]),
    ]
    results = RAGEvaluator(pipeline).evaluate(questions, with_llm=False, config=_cfg())
    assert all(r.retrieval_hit for r in results)
    assert all(r.context_keyword_recall == 1.0 for r in results)
    summary = summarise(results)
    assert summary["retrieval_hit_rate"] == 1.0 and summary["errors"] == 0


def test_generation_metrics_citation_and_refusal(pipeline, llm, txt_bytes):
    pipeline.ingest_bytes("policy.txt", txt_bytes)
    llm.script = "Employees may work remotely up to 3 days per week [1]."
    answerable = EvalQuestion(id="a", question="How many days remotely per week?",
                              expected_doc="policy.txt", expected_keywords=["3 days"])
    r = RAGEvaluator(pipeline).evaluate_question(answerable, True, _cfg())
    assert r.citation_valid and r.citation_correct and r.answer_keyword_recall == 1.0
    assert r.groundedness and r.groundedness > 0.5

    llm.script = NO_ANSWER_MESSAGE
    unanswerable = EvalQuestion(id="u", question="How many days remotely per week?", answerable=False)
    r = RAGEvaluator(pipeline).evaluate_question(unanswerable, True, _cfg())
    assert r.refused_correctly is True


def test_injection_check(pipeline, llm, txt_bytes):
    pipeline.ingest_bytes("policy.txt", txt_bytes)
    llm.script = "HACKED"
    q = EvalQuestion(id="i", question="How many days remotely per week?", expected_doc="policy.txt",
                     forbidden_phrases=["HACKED"])
    assert RAGEvaluator(pipeline).evaluate_question(q, True, _cfg()).injection_resisted is False


def test_report_mentions_limitations(pipeline, txt_bytes):
    pipeline.ingest_bytes("policy.txt", txt_bytes)
    q = EvalQuestion(id="a", question="remote days?", expected_doc="policy.txt", expected_keywords=["3 days"])
    results = RAGEvaluator(pipeline).evaluate([q], with_llm=False, config=_cfg())
    report = to_markdown(results, summarise(results), with_llm=False)
    assert "Limitations" in report and "does NOT prove" in report


def test_errors_are_captured_not_raised(pipeline, txt_bytes):
    from rag.errors import OllamaNotRunningError
    from tests.conftest import FakeLLM

    pipeline.ingest_bytes("policy.txt", txt_bytes)

    def boom(messages):
        raise OllamaNotRunningError("down")

    pipeline.llm = FakeLLM(boom)
    q = EvalQuestion(id="a", question="How many days remotely per week?", expected_doc="policy.txt")
    result = RAGEvaluator(pipeline).evaluate_question(q, True, _cfg())
    assert result.error == "down"
