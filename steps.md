# Runbook — OpenAI + LangSmith + Evaluation

## 1. Install

```bash
python -m venv resume_project
resume_project\Scripts\activate
pip install -r requirements.txt
```

## 2. Create `.env`

Copy `.env.example` to `.env` and set:

- `OPENAI_API_KEY`
- `PINECONE_API_KEY`
- `TAVILY_API_KEY`
- `LANGSMITH_API_KEY`

Recommended:
- `OPENAI_MODEL=gpt-4o-mini`
- `EMBEDDING_MODEL=text-embedding-3-small`
- `EMBEDDING_DIMENSIONS=1536`
- `LANGSMITH_TRACING=true`

## 3. Rebuild the Pinecone knowledge base

The project previously used Gemini embeddings. OpenAI `text-embedding-3-small` uses a different vector dimension, so the app detects a dimension mismatch and recreates the demo index.

Then ingest the sample KB:

```bash
python ingest_sample_kb.py
```

## 4. Run UI

```bash
python run.py
```

Open:

```text
http://127.0.0.1:8000
```

## 5. Run evaluation

Private KB + direct cases:

```bash
python -m evaluation.run_evaluation
```

Full evaluation including Tavily:

```bash
python -m evaluation.run_evaluation --include-web
```

The terminal prints errors with tracebacks, and results are saved under `results/`.

## 6. LangSmith

After starting the app and asking questions, open LangSmith and select the project named by `LANGSMITH_PROJECT`. You should see the root agent trace plus nested LangGraph/LLM calls.

## 7. Resume evidence

Do not claim an evaluation percentage until the final evaluation has actually been run with the configured keys and a clean dataset. Use the generated `results/evaluation_report.json` as the source of truth.
