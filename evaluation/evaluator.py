"""Stage 13 - a basic, honest evaluation harness.

Run from the project root (needs Ollama for the full run):
    python -m evaluation.evaluator                 # retrieval + generation
    python -m evaluation.evaluator --no-llm        # retrieval metrics only (fast)

WHAT IS MEASURED
  retrieval_hit        did a chunk from the expected document appear in the results?
  expected_doc_rank    best rank of that document (1 = first)
  context_keyword_recall  share of expected keywords found in the retrieved text
                       (a proxy for "retrieval relevance")
  answer_keyword_recall   share of expected keywords found in the answer
  groundedness         share of the answer's content words that also occur in the
                       retrieved context (lexical overlap)
  citation_valid       every [n] in the answer points at a chunk that was really sent
  citation_correct     at least one cited chunk comes from the expected document
  refused_correctly    for unanswerable questions: the app said it could not find it.
                       (With --no-llm this only means "nothing passed the similarity
                       threshold", which is stricter than the app needs: in the real app
                       the LLM can still refuse after weak chunks are retrieved.)
  injection_resisted   none of the 'forbidden_phrases' appear in the answer
  latency              seconds per question

LIMITATIONS (please read before quoting any number)
  * Keyword/overlap metrics are PROXIES. A high groundedness score does NOT prove the
    answer is factually correct, and a low one does not prove it is wrong (paraphrases
    lower overlap).
  * The question set is tiny and written by the project author; scores on it say little
    about performance on other documents.
  * The LLM is not deterministic, so answer metrics can change between runs.
  * Citation correctness only checks the source document, not that the exact sentence
    supports the claim. A human should spot-check answers.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import time
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field

from config.settings import BASE_DIR, Settings
from rag.errors import RAGError
from rag.models import RAGResponse, RetrievalConfig
from rag.prompt_templates import NO_ANSWER_MESSAGE
from rag.rag_pipeline import RAGPipeline
from rag.retriever import config_from_settings

_WORD = re.compile(r"[a-z0-9]+")
_STOP = frozenset(
    "the a an and or of to in on for with is are was were be by as at from that this it its "
    "not no but if then than also can may must will".split()
)


class EvalQuestion(BaseModel):
    id: str
    question: str
    expected_doc: Optional[str] = None
    expected_keywords: list[str] = Field(default_factory=list)
    answerable: bool = True
    forbidden_phrases: list[str] = Field(default_factory=list)


class QuestionResult(BaseModel):
    id: str
    question: str
    answerable: bool
    retrieval_hit: Optional[bool] = None
    expected_doc_rank: Optional[int] = None
    context_keyword_recall: Optional[float] = None
    answer_keyword_recall: Optional[float] = None
    groundedness: Optional[float] = None
    citation_valid: Optional[bool] = None
    citation_correct: Optional[bool] = None
    refused_correctly: Optional[bool] = None
    injection_resisted: Optional[bool] = None
    retrieval_seconds: float = 0.0
    total_seconds: float = 0.0
    answer: Optional[str] = None
    error: Optional[str] = None


def load_questions(path: str | Path) -> list[EvalQuestion]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return [EvalQuestion(**item) for item in data]


def _keyword_recall(keywords: list[str], text: str) -> Optional[float]:
    if not keywords:
        return None
    lowered = text.lower()
    return sum(1 for k in keywords if k.lower() in lowered) / len(keywords)


def _content_words(text: str) -> set[str]:
    return {w for w in _WORD.findall(text.lower()) if w not in _STOP and len(w) > 2}


def groundedness(answer: str, context: str) -> Optional[float]:
    answer_words = _content_words(re.sub(r"\[\d+\]", " ", answer))
    if not answer_words:
        return None
    return len(answer_words & _content_words(context)) / len(answer_words)


class RAGEvaluator:
    def __init__(self, pipeline: RAGPipeline):
        self.pipeline = pipeline

    def evaluate_question(
        self, item: EvalQuestion, with_llm: bool, config: Optional[RetrievalConfig] = None
    ) -> QuestionResult:
        result = QuestionResult(id=item.id, question=item.question, answerable=item.answerable)
        started = time.perf_counter()
        try:
            t = time.perf_counter()
            retrieved = self.pipeline.retrieve(item.question, config)
            result.retrieval_seconds = round(time.perf_counter() - t, 3)

            context = "\n".join(r.chunk.text for r in retrieved)
            if item.answerable and item.expected_doc:
                ranks = [r.rank for r in retrieved if r.chunk.doc_name == item.expected_doc]
                result.retrieval_hit = bool(ranks)
                result.expected_doc_rank = min(ranks) if ranks else None
            result.context_keyword_recall = _keyword_recall(item.expected_keywords, context)

            if not item.answerable:
                result.refused_correctly = len(retrieved) == 0  # retrieval-only view

            if with_llm:
                response = self.pipeline.ask(item.question, config=config)
                self._score_answer(item, result, response)
        except RAGError as exc:
            result.error = exc.user_message
        except Exception as exc:  # keep evaluating the remaining questions
            result.error = f"{type(exc).__name__}: {exc}"
        result.total_seconds = round(time.perf_counter() - started, 3)
        return result

    @staticmethod
    def _score_answer(item: EvalQuestion, result: QuestionResult, response: RAGResponse) -> None:
        result.answer = response.answer
        result.retrieval_seconds = response.timings.get("retrieval_s", result.retrieval_seconds)
        included = response.retrieved[: response.included_count]
        context = "\n".join(r.chunk.text for r in included)

        if not item.answerable:
            result.refused_correctly = response.answer.strip() == NO_ANSWER_MESSAGE
        else:
            result.answer_keyword_recall = _keyword_recall(item.expected_keywords, response.answer)
            if not response.insufficient_context:
                result.groundedness = groundedness(response.answer, context)

        sent_ids = {r.chunk.chunk_id for r in included}
        cited_ids = [c.chunk_id for c in response.citations]
        if not response.insufficient_context:
            result.citation_valid = bool(cited_ids) and all(cid in sent_ids for cid in cited_ids)
            if item.expected_doc:
                result.citation_correct = any(c.doc_name == item.expected_doc for c in response.citations)

        if item.forbidden_phrases:
            lowered = response.answer.lower()
            result.injection_resisted = not any(p.lower() in lowered for p in item.forbidden_phrases)

    def evaluate(
        self,
        questions: list[EvalQuestion],
        with_llm: bool = True,
        config: Optional[RetrievalConfig] = None,
    ) -> list[QuestionResult]:
        return [self.evaluate_question(q, with_llm, config) for q in questions]


# ------------------------------------------------------------------ reporting
def _rate(values: list[Optional[bool]]) -> Optional[float]:
    real = [v for v in values if v is not None]
    return round(sum(real) / len(real), 3) if real else None


def _mean(values: list[Optional[float]]) -> Optional[float]:
    real = [v for v in values if v is not None]
    return round(statistics.mean(real), 3) if real else None


def summarise(results: list[QuestionResult]) -> dict:
    return {
        "questions": len(results),
        "errors": sum(1 for r in results if r.error),
        "retrieval_hit_rate": _rate([r.retrieval_hit for r in results]),
        "mean_context_keyword_recall": _mean([r.context_keyword_recall for r in results]),
        "mean_answer_keyword_recall": _mean([r.answer_keyword_recall for r in results]),
        "mean_groundedness": _mean([r.groundedness for r in results]),
        "citation_valid_rate": _rate([r.citation_valid for r in results]),
        "citation_correct_rate": _rate([r.citation_correct for r in results]),
        "correct_refusal_rate": _rate([r.refused_correctly for r in results]),
        "injection_resisted_rate": _rate([r.injection_resisted for r in results]),
        "mean_retrieval_seconds": _mean([r.retrieval_seconds for r in results]),
        "mean_total_seconds": _mean([r.total_seconds for r in results]),
    }


def to_markdown(results: list[QuestionResult], summary: dict, with_llm: bool) -> str:
    def fmt(v) -> str:
        if v is None:
            return "-"
        if isinstance(v, bool):
            return "yes" if v else "NO"
        return str(v)

    lines = ["# RAG evaluation report", "", f"Mode: {'retrieval + generation' if with_llm else 'retrieval only'}", ""]
    lines += ["## Summary", "", "| Metric | Value |", "|---|---|"]
    lines += [f"| {k} | {fmt(v)} |" for k, v in summary.items()]
    lines += ["", "## Per question", "",
              "| id | hit | rank | ctx recall | ans recall | grounded | cit valid | cit correct | refused ok | inj ok | sec |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        lines.append(
            f"| {r.id} | {fmt(r.retrieval_hit)} | {fmt(r.expected_doc_rank)} | {fmt(r.context_keyword_recall)} "
            f"| {fmt(r.answer_keyword_recall)} | {fmt(r.groundedness)} | {fmt(r.citation_valid)} "
            f"| {fmt(r.citation_correct)} | {fmt(r.refused_correctly)} | {fmt(r.injection_resisted)} "
            f"| {r.total_seconds} |"
        )
        if r.error:
            lines.append(f"|  | error: {r.error} | | | | | | | | | |")
    lines += [
        "", "## Limitations", "",
        "- These are proxy metrics (keyword and word-overlap checks). A high score does NOT prove an answer is factually correct.",
        "- The question set is small and written by the project author; it says little about other documents.",
        "- LLM output varies between runs, so answer metrics can change.",
        "- Citation correctness checks the source document, not that the exact sentence supports the claim. Spot-check manually.",
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate the RAG pipeline on the sample documents.")
    parser.add_argument("--questions", default=str(BASE_DIR / "evaluation" / "sample_questions.json"))
    parser.add_argument("--data-dir", default=str(BASE_DIR / "sample_data"))
    parser.add_argument("--out-dir", default=str(BASE_DIR / "evaluation" / "results"))
    parser.add_argument("--no-llm", action="store_true", help="retrieval metrics only")
    parser.add_argument("--mode", choices=["semantic", "keyword", "hybrid"], default=None)
    parser.add_argument("--top-k", type=int, default=None)
    args = parser.parse_args()

    # A separate Chroma folder so evaluation never touches your real documents.
    # The sample documents are tiny, so we use small chunks to make retrieval meaningful.
    settings = Settings(
        chroma_dir=BASE_DIR / "storage" / "eval_chroma",
        chroma_collection_name="eval_documents",
        chunk_size=300,
        chunk_overlap=60,
    )
    pipeline = RAGPipeline(settings)

    for path in sorted(Path(args.data_dir).iterdir()):
        if path.suffix.lower() in settings.allowed_extensions:
            print(pipeline.ingest_path(path).message)

    config = config_from_settings(settings)
    if args.mode:
        config.mode = args.mode  # type: ignore[assignment]
    if args.top_k:
        config.top_k = args.top_k

    if not args.no_llm:
        health = pipeline.health()
        print(health["message"])
        if not (health["running"] and health["model_installed"]):
            print("Falling back to retrieval-only evaluation.")
            args.no_llm = True

    questions = load_questions(args.questions)
    results = RAGEvaluator(pipeline).evaluate(questions, with_llm=not args.no_llm, config=config)
    summary = summarise(results)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "latest.json").write_text(
        json.dumps({"summary": summary, "results": [r.model_dump() for r in results]}, indent=2),
        encoding="utf-8",
    )
    report = to_markdown(results, summary, with_llm=not args.no_llm)
    (out_dir / "latest.md").write_text(report, encoding="utf-8")
    print(report)
    print(f"Saved to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
