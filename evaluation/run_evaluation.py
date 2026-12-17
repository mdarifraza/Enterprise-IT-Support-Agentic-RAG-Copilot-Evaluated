"""
Run evaluation against the real LangGraph Agentic RAG workflow.

Usage:
    python -m evaluation.run_evaluation
    python -m evaluation.run_evaluation --include-web
"""

from __future__ import annotations

import argparse
import csv
import json
import time
import traceback
from pathlib import Path

from app.rag.workflow import ask
from evaluation.llm_judge import evaluate_case

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "evaluation" / "dataset" / "eval_dataset.json"
RESULTS = ROOT / "results"


def mean(values):
    values = [v for v in values if v is not None]
    return round(sum(values) / len(values), 4) if values else None


def run(include_web: bool = False):
    cases = json.loads(DATASET.read_text(encoding="utf-8"))
    if not include_web:
        cases = [c for c in cases if not c["id"].startswith("WEB-")]

    RESULTS.mkdir(parents=True, exist_ok=True)
    rows = []

    for case in cases:
        print(f"\nEvaluating {case['id']}: {case['question']}")
        started = time.perf_counter()

        try:
            result = ask(case["question"])
            latency = time.perf_counter() - started
            row = evaluate_case(case, result)
            row["latency_seconds"] = round(latency, 3)
            row["status"] = "ok"
        except Exception as exc:
            latency = time.perf_counter() - started
            row = {
                "id": case["id"],
                "question": case["question"],
                "status": "error",
                "error_type": type(exc).__name__,
                "error": str(exc),
                "traceback": traceback.format_exc(),
                "latency_seconds": round(latency, 3),
            }
            print(f"  ERROR: {type(exc).__name__}: {exc}")

        rows.append(row)
        print(f"  status={row['status']} latency={row['latency_seconds']}s")

    csv_path = RESULTS / "evaluation_results.csv"
    if rows:
        fieldnames = sorted({key for row in rows for key in row.keys()})
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                clean = dict(row)
                for key, value in clean.items():
                    if isinstance(value, (list, dict)):
                        clean[key] = json.dumps(value, ensure_ascii=False)
                writer.writerow(clean)

    successful = [r for r in rows if r.get("status") == "ok"]

    report = {
        "total_cases": len(rows),
        "successful_cases": len(successful),
        "error_rate": round(
            (len(rows) - len(successful)) / len(rows), 4
        ) if rows else None,
        "metrics": {
            "faithfulness": mean([r.get("faithfulness") for r in successful]),
            "answer_relevancy": mean([r.get("answer_relevancy") for r in successful]),
            "context_precision": mean([r.get("context_precision") for r in successful]),
            "context_recall": mean([r.get("context_recall") for r in successful]),
            "answer_correctness": mean([r.get("answer_correctness") for r in successful]),
            "route_accuracy": mean([
                1.0 if r.get("route_accuracy") is True else
                0.0 if r.get("route_accuracy") is False else None
                for r in successful
            ]),
            "source_accuracy": mean([
                1.0 if r.get("source_accuracy") is True else
                0.0 if r.get("source_accuracy") is False else None
                for r in successful
            ]),
            "average_latency_seconds": mean([
                r.get("latency_seconds") for r in successful
            ]),
        },
    }

    m = report["metrics"]
    quality_components = [
        m.get("faithfulness"),
        m.get("answer_relevancy"),
        m.get("context_precision"),
        m.get("context_recall"),
        m.get("answer_correctness"),
        m.get("route_accuracy"),
        m.get("source_accuracy"),
    ]
    quality_components = [v for v in quality_components if v is not None]
    report["overall_quality_score"] = (
        round(sum(quality_components) / len(quality_components), 4)
        if quality_components else None
    )
    report["quality_gate"] = (
        "PASS"
        if report["error_rate"] == 0
        and report["overall_quality_score"] is not None
        and report["overall_quality_score"] >= 0.85
        else "FAIL"
    )

    report_path = RESULTS / "evaluation_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n================ EVALUATION SUMMARY ================")
    print(json.dumps(report, indent=2))
    print(f"\nDetailed CSV: {csv_path}")
    print(f"Summary JSON: {report_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--include-web",
        action="store_true",
        help="Include dynamic Tavily web-search cases. This consumes external-search quota.",
    )
    args = parser.parse_args()
    run(include_web=args.include_web)
