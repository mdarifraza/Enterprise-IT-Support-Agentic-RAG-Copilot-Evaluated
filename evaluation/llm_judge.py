"""
LLM-as-a-Judge evaluation for the Enterprise IT Support Agentic RAG Copilot.

This module evaluates the real LangGraph workflow; it does not use a mock RAG pipeline.
"""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import BaseModel, Field
from app.rag.workflow import llm


class Score(BaseModel):
    score: float = Field(ge=0, le=1)
    reason: str = ""


def _judge(prompt: str) -> Score:
    grader = llm().with_structured_output(Score, method="json_mode")
    return grader.invoke(prompt)


def _context_from_result(result: dict[str, Any]) -> str:
    kb = result.get("kb_docs") or []
    parts = []
    for i, doc in enumerate(kb, 1):
        parts.append(
            f"[KB CHUNK {i}]\n"
            f"Source: {doc.metadata.get('source', 'unknown')}\n"
            f"{doc.page_content}"
        )
    if result.get("web_results"):
        parts.append("[WEB EVIDENCE]\n" + result["web_results"])
    return "\n\n".join(parts)


def faithfulness(question: str, answer: str, context: str) -> Score:
    return _judge(f"""
You are evaluating groundedness of an enterprise IT support answer.
Score 1.0 only when the answer is fully supported by the supplied evidence.
Score 0.0 when it contains unsupported claims or hallucinations.
Do not penalize concise wording.

Question:
{question}

Answer:
{answer}

Evidence:
{context}

Return JSON with score between 0 and 1 and a short reason.
""")


def answer_relevancy(question: str, answer: str) -> Score:
    return _judge(f"""
Evaluate how directly the answer addresses the user's question.
Score 1.0 for a direct, complete, useful answer; lower scores for irrelevant,
evasive, overly generic, or incomplete answers.

Question:
{question}

Answer:
{answer}

Return JSON with score between 0 and 1 and a short reason.
""")


def answer_correctness(question: str, answer: str, reference: str) -> Score:
    return _judge(f"""
Compare an enterprise IT support assistant's answer with the reference answer.
Score 1.0 when the answer is factually equivalent and does not contradict the reference.
Partial credit is allowed when only some important facts are covered.
Do not require identical wording.

Question:
{question}

Reference answer:
{reference}

Assistant answer:
{answer}

Return JSON with score between 0 and 1 and a short reason.
""")


def context_precision(question: str, answer: str, result: dict[str, Any]) -> Score:
    docs = result.get("kb_docs") or []
    if not docs:
        return Score(score=1.0 if result.get("source_used") in {"direct", "web_search", "insufficient_evidence"} else 0.0,
                     reason="No private KB chunks were used.")
    relevant = 0
    reasons = []
    for i, doc in enumerate(docs, 1):
        s = _judge(f"""
Is this retrieved enterprise IT knowledge-base chunk relevant to answering the question?
Score 1 only if it contains information that materially helps answer the question.
Question: {question}
Chunk:
{doc.page_content}
Return JSON with score 0 or 1 and a short reason.
""")
        relevant += 1 if s.score >= 0.5 else 0
        reasons.append(f"chunk {i}: {s.reason}")
    return Score(score=relevant / len(docs), reason="; ".join(reasons))


def context_recall(question: str, reference: str, context: str) -> Score:
    if not reference:
        return Score(score=1.0, reason="No reference answer supplied; recall skipped.")
    return _judge(f"""
Evaluate whether the supplied retrieved evidence contains the important facts needed
to produce the reference answer.
Score 1.0 if all important facts are supported by the evidence; partial credit otherwise.

Question:
{question}

Reference answer:
{reference}

Retrieved evidence:
{context}

Return JSON with score between 0 and 1 and a short reason.
""")


def evaluate_case(case: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    question = case["question"]
    answer = result.get("answer", "")
    context = _context_from_result(result)

    f = faithfulness(question, answer, context)
    r = answer_relevancy(question, answer)
    cp = context_precision(question, answer, result)
    cr = context_recall(question, case.get("ground_truth", ""), context)

    if case.get("ground_truth"):
        ac = answer_correctness(question, answer, case["ground_truth"])
        correctness = ac.score
        correctness_reason = ac.reason
    else:
        correctness = None
        correctness_reason = "Skipped: no stable reference answer."

    route_expected = case.get("expected_route")
    route_actual = "direct" if "Direct response" in " ".join(result.get("trace", [])) else "kb"
    route_ok = route_expected == route_actual if route_expected else None

    source_expected = case.get("expected_source")
    source_actual = result.get("source_used")
    source_ok = source_expected == source_actual if source_expected else None

    return {
        "id": case["id"],
        "question": question,
        "answer": answer,
        "expected_route": route_expected,
        "actual_route": route_actual,
        "route_accuracy": route_ok,
        "expected_source": source_expected,
        "actual_source": source_actual,
        "source_accuracy": source_ok,
        "faithfulness": round(f.score, 4),
        "answer_relevancy": round(r.score, 4),
        "context_precision": round(cp.score, 4),
        "context_recall": round(cr.score, 4),
        "answer_correctness": None if correctness is None else round(correctness, 4),
        "faithfulness_reason": f.reason,
        "relevancy_reason": r.reason,
        "precision_reason": cp.reason,
        "recall_reason": cr.reason,
        "correctness_reason": correctness_reason,
        "retry_count": result.get("retry_count", 0),
        "trace": result.get("trace", []),
    }
