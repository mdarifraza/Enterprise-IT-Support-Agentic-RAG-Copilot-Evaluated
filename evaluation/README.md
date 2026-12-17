# Evaluation

This project includes an offline evaluation harness over the real LangGraph workflow.

## Metrics

- Faithfulness
- Answer relevancy
- Context precision
- Context recall
- Answer correctness
- Route accuracy
- Source accuracy
- Retry count
- Latency
- Overall quality score
- Error rate / quality gate

The judge uses the same OpenAI chat model configured in `OPENAI_MODEL`.

## Run

```bash
python -m evaluation.run_evaluation
```

Include Tavily web cases:

```bash
python -m evaluation.run_evaluation --include-web
```

Results:

```text
results/evaluation_results.csv
results/evaluation_report.json
```

The web UI can display the latest report through **View Evaluation**.
