# 🚀 Enterprise IT Support Agentic RAG Copilot

> **Production-style Agentic RAG + Evaluation + Docker + AWS EC2 +
> GitHub Actions CI/CD**

An enterprise-style IT Support Copilot that uses **LangGraph, FastAPI,
OpenAI, Pinecone, Tavily, LangSmith and Docker** to answer employee
IT-support questions using trusted company knowledge first, while
intelligently falling back to web search when the private knowledge base
is insufficient.

The project also includes a **real evaluation harness** that evaluates
the same LangGraph workflow used by the application and measures RAG
quality, agent routing, source selection, latency and error rate.

------------------------------------------------------------------------

## 📌 Project Overview

### Business Problem

Enterprise employees repeatedly ask IT-support questions such as:

-   How do I connect to the company VPN?
-   Can I share my MFA code with IT support?
-   How do I reset my company password?
-   What should I do when a work application stops working?
-   What is the latest vendor/outage guidance?

A traditional chatbot can:

-   retrieve irrelevant information,
-   hallucinate answers,
-   use public web information when internal policy should be preferred,
-   fail when the first retrieval attempt is weak.

This project solves that using an **Agentic RAG workflow**.

### Core Business Goal

The system:

1.  Searches the trusted private IT knowledge base first.
2.  Grades the retrieved evidence.
3.  Uses Tavily web search only when private evidence is insufficient.
4.  Grades web evidence.
5.  Rewrites weak queries and retries when necessary.
6.  Generates a grounded final answer.
7.  Exposes the decision path/trace for transparency.
8.  Allows authorized users to ingest new company documents.

------------------------------------------------------------------------

# 🏗️ High-Level Architecture

``` text
                         ┌──────────────────────┐
                         │      Employee        │
                         │       / User         │
                         └──────────┬───────────┘
                                    │
                                    ▼
                         ┌──────────────────────┐
                         │ HTML / CSS / JS UI   │
                         └──────────┬───────────┘
                                    │
                              POST /api/chat
                                    │
                                    ▼
                         ┌──────────────────────┐
                         │       FastAPI        │
                         │    REST Backend      │
                         └──────────┬───────────┘
                                    │
                                    ▼
                         ┌──────────────────────┐
                         │      LangGraph       │
                         │  Agentic RAG Engine  │
                         └──────────┬───────────┘
                                    │
                  ┌─────────────────┴─────────────────┐
                  │                                   │
                  ▼                                   ▼
        ┌───────────────────┐               ┌──────────────────┐
        │   Private KB      │               │   Tavily Search  │
        │     Pinecone      │               │   Web Fallback   │
        └─────────┬─────────┘               └────────┬─────────┘
                  │                                   │
                  └─────────────────┬─────────────────┘
                                    ▼
                         ┌──────────────────────┐
                         │       OpenAI         │
                         │ LLM + Embeddings     │
                         └──────────┬───────────┘
                                    │
                                    ▼
                         ┌──────────────────────┐
                         │ Grounded IT Answer   │
                         │ + Trace + Citations  │
                         └──────────────────────┘
```

------------------------------------------------------------------------

# 🤖 Agentic RAG Workflow

Normal RAG:

``` text
Question
   ↓
Retrieve
   ↓
Generate
```

This project is Agentic RAG:

``` text
Question
   ↓
Route Question
   │
   ├── Direct conversation
   │        ↓
   │     Direct Answer
   │
   └── IT Support Question
            ↓
      Retrieve Private KB
            ↓
       Grade Evidence
          /       \
       GOOD       WEAK
        │           │
        ▼           ▼
   Generate     Tavily Search
   from KB          ↓
                Grade Web
                  /   \
               GOOD   WEAK
                │       │
                ▼       ▼
           Web Answer  Rewrite Query
                           ↓
                    Retry Private KB
                           ↓
                    Retry Guard / Limit
                           ↓
                    Insufficient Evidence
```

### Why is it Agentic?

The system does not blindly follow one fixed RAG path.

It makes decisions based on the current state:

``` text
Route
  ↓
Retrieve
  ↓
Evaluate evidence
  ↓
Choose source
  ↓
Rewrite if required
  ↓
Retry
  ↓
Generate grounded answer
```

------------------------------------------------------------------------

# 🧠 Main Technology Stack

  ---------------------------------------------------------------------------------
  Layer                   Technology                 Purpose
  ----------------------- -------------------------- ------------------------------
  Agent workflow          LangGraph                  Stateful workflow and
                                                     conditional routing

  LLM                     OpenAI                     Routing, grading, rewriting
                                                     and answer generation

  Embeddings              OpenAI                     1536-dimensional semantic
                          `text-embedding-3-small`   embeddings

  Vector database         Pinecone                   Private enterprise knowledge
                                                     base

  Web search              Tavily                     External/current-information
                                                     fallback

  API                     FastAPI                    REST backend

  Frontend                HTML/CSS/JavaScript        Employee-facing UI

  Audit                   SQLite                     Decision-path/query logging

  Observability           LangSmith                  Tracing and workflow
                                                     visibility

  Packaging               Docker                     Reproducible container
                                                     deployment

  CI/CD                   GitHub Actions             Automated
                                                     build/test/deployment

  Cloud                   AWS EC2                    Application hosting

  Container Registry      Docker Hub                 Docker image storage
  ---------------------------------------------------------------------------------

> Note: Earlier/reference documentation in the project mentions Groq,
> but the current evaluated implementation uses **OpenAI for the
> LLM/chat calls and embeddings**, with Tavily remaining the web-search
> provider.

------------------------------------------------------------------------

# 📁 Project Structure

``` text
Enterprise-IT-Support-Agentic-RAG-Copilot-Evaluated/
│
├── app/
│   ├── api/
│   │   └── routes.py
│   │
│   ├── core/
│   │   ├── config.py
│   │   └── logging.py
│   │
│   ├── rag/
│   │   ├── state.py
│   │   ├── vectorstore.py
│   │   └── workflow.py
│   │
│   ├── services/
│   │   ├── audit.py
│   │   └── ingestion.py
│   │
│   └── main.py
│
├── data/
│   └── sample_kb/
│
├── evaluation/
│   ├── dataset/
│   │   └── eval_dataset.json
│   ├── llm_judge.py
│   ├── run_evaluation.py
│   └── README.md
│
├── results/
│   ├── evaluation_results.csv
│   └── evaluation_report.json
│
├── static/
├── templates/
├── uploads/
│
├── Dockerfile
├── requirements.txt
├── ingest_sample_kb.py
├── run.py
├── test.py
└── README.md
```

------------------------------------------------------------------------

# 🔄 Knowledge Ingestion Pipeline

Company documents can be uploaded and indexed into Pinecone.

Supported document types:

-   PDF
-   TXT
-   Markdown
-   DOCX

Pipeline:

``` text
Company Document
       ↓
Document Validation
       ↓
Text Extraction
       ↓
Recursive Chunking
       ↓
OpenAI Embeddings
       ↓
Pinecone Index
       ↓
Available for Retrieval
```

This means a new company policy can be added without changing the
application code.

------------------------------------------------------------------------

# 🔌 API Endpoints

## Health Check

``` http
GET /api/health
```

Used to verify that the FastAPI service is running.

## Chat

``` http
POST /api/chat
```

Example:

``` json
{
  "question": "How do I reset my company password?"
}
```

The response can contain:

-   final answer,
-   selected source,
-   trace/decision path,
-   citations.

Example trace:

``` text
Router → KB
Private KB retrieval → 4 chunks
KB evidence grade → GOOD
Answer generation → PRIVATE KB
```

## Document Ingestion

``` http
POST /api/ingest
```

The endpoint is protected using the `X-Admin-Key` header.

------------------------------------------------------------------------

# 🧪 Evaluation Framework

The project does not only evaluate the final text.

It evaluates the **real application workflow**.

``` text
Evaluation Dataset
       ↓
evaluation.run_evaluation
       ↓
app.rag.workflow.ask()
       ↓
Route Decision
       ↓
Private KB Retrieval
       ↓
Evidence Grading
       ↓
Tavily Fallback
       ↓
Query Rewrite / Retry
       ↓
Final Answer
       ↓
LLM-as-a-Judge
       ↓
Metrics
       ↓
CSV + JSON Report
```

The evaluation runner imports the same `ask()` workflow used by the
application, so evaluation is performed against the actual Agentic RAG
pipeline rather than a mock implementation.

------------------------------------------------------------------------

# 📊 Evaluation Metrics

### RAG Metrics

  -----------------------------------------------------------------------
  Metric                              Meaning
  ----------------------------------- -----------------------------------
  Faithfulness                        Whether the answer is supported by
                                      retrieved evidence

  Answer Relevancy                    Whether the answer directly
                                      addresses the question

  Context Precision                   How relevant the retrieved context
                                      is

  Context Recall                      Whether important reference
                                      information was retrieved

  Answer Correctness                  Agreement with the reference answer
  -----------------------------------------------------------------------

### Agent Metrics

  Metric            Meaning
  ----------------- ---------------------------------
  Route Accuracy    Correct direct vs KB routing
  Source Accuracy   Correct final source selection
  Retry Count       Number of query-rewrite retries

### System Metrics

  Metric                  Meaning
  ----------------------- -------------------------------
  Latency                 End-to-end execution time
  Error Rate              Failed evaluation cases
  Overall Quality Score   Aggregate quality measurement
  Quality Gate            PASS/FAIL decision

------------------------------------------------------------------------

# ▶️ Run Evaluation

### Stable/private-KB cases

``` bash
python -m evaluation.run_evaluation
```

### Include live Tavily web-search cases

``` bash
python -m evaluation.run_evaluation --include-web
```

> `--include-web` performs live Tavily searches and can consume Tavily
> API quota.

Results are written to:

``` text
results/evaluation_results.csv
results/evaluation_report.json
```

------------------------------------------------------------------------

# 🏆 Evaluation Results

The evaluation report currently committed in this repository contains:

  Metric                        Result
  ----------------------- ------------
  Total cases                       12
  Successful cases                  12
  Error rate                      0.0%
  Faithfulness                    100%
  Answer relevancy              95.83%
  Context precision             33.33%
  Context recall                  100%
  Answer correctness              100%
  Route accuracy                  100%
  Source accuracy                 100%
  Average latency           4.5008 sec
  Overall quality score         89.88%
  Quality gate                    PASS

These are the results currently stored in
`results/evaluation_report.json`. Run the evaluation again with your own
configured API keys before using a new percentage as a resume claim.

------------------------------------------------------------------------

# 🐳 Dockerization

The application is containerized using Docker.

The Dockerfile:

-   uses Python 3.11 slim,
-   installs `requirements.txt`,
-   copies the application,
-   exposes port `8080`,
-   starts FastAPI using Uvicorn.

Build:

``` bash
docker build -t enterprise-it-support-agent:latest .
```

Run:

``` bash
docker run -d \
  --name enterprise-it-support-agent \
  -p 8000:8080 \
  --env-file .env \
  enterprise-it-support-agent:latest
```

Application:

``` text
http://localhost:8000
```

Swagger:

``` text
http://localhost:8000/docs
```

Important:

``` text
Host Port      Container Port
   8000   →        8080
```

------------------------------------------------------------------------

# ☁️ AWS EC2 Deployment

The application was deployed to an **AWS EC2 instance** using Docker.

Deployment architecture:

``` text
Developer
    │
    │ git push origin main
    ▼
GitHub Repository
    │
    ▼
GitHub Actions
    │
    ├── Continuous Integration
    │       ├── Checkout
    │       ├── Python 3.11
    │       ├── Install dependencies
    │       ├── Syntax check
    │       └── Docker build
    │
    ├── Build & Push Docker Image
    │       │
    │       ▼
    │    Docker Hub
    │
    └── Deploy
            │
            ▼
      AWS EC2 Self-Hosted Runner
            │
            ├── Docker Hub login
            ├── docker pull
            ├── stop old container
            ├── run new container
            └── health check
```

------------------------------------------------------------------------

# 🔁 CI/CD Pipeline

The GitHub Actions workflow uses three stages.

## 1. Continuous Integration

``` text
Checkout Repository
       ↓
Setup Python 3.11
       ↓
Install requirements
       ↓
Python syntax check
       ↓
Docker build test
```

## 2. Build and Push

``` text
Docker Build
     ↓
Docker Hub Login
     ↓
Build Image
     ↓
Push :main
     ↓
Push :sha-<commit>
```

Two image tags are maintained:

``` text
<docker-username>/<image-name>:main
<docker-username>/<image-name>:sha-<commit-sha>
```

## 3. Deploy to EC2

The EC2 machine acts as a **GitHub Actions self-hosted runner**.

Deployment:

``` text
Docker Hub
    ↓
docker pull
    ↓
Remove old container
    ↓
Start new container
    ↓
Port 8000 → 8080
    ↓
Health check
```

Container name:

``` text
enterprise-it-support-agent
```

Docker restart policy:

``` text
--restart unless-stopped
```

------------------------------------------------------------------------

# 🔐 GitHub Actions Secrets

The deployment workflow uses GitHub Secrets instead of committing API
keys.

Required secrets:

``` text
DOCKER_USERNAME
DOCKER_PASSWORD
IMAGE_NAME
ENV_FILE
```

`ENV_FILE` contains the application's environment configuration.

Typical variables include:

``` text
OPENAI_API_KEY
OPENAI_MODEL
EMBEDDING_MODEL
EMBEDDING_DIMENSIONS

PINECONE_API_KEY
PINECONE_INDEX_NAME
PINECONE_NAMESPACE

TAVILY_API_KEY

LANGSMITH_API_KEY
LANGSMITH_TRACING
LANGSMITH_PROJECT
LANGSMITH_ENDPOINT

TOP_K
MAX_RETRIES
ADMIN_API_KEY
APP_ENV

LANGCHAIN_API_KEY
LANGCHAIN_ENDPOINT
LANGCHAIN_TRACING_V2
LANGCHAIN_PROJECT
```

### Security Rules

Never commit:

``` text
.env
API keys
Passwords
Cloud credentials
Docker Hub passwords
Private tokens
```

Use GitHub Secrets or AWS Secrets Manager/Parameter Store for
production-grade secret management.

------------------------------------------------------------------------

# 🌐 AWS Security Group

For the deployed FastAPI application, the EC2 Security Group must allow
the application port.

Example:

``` text
Type: Custom TCP
Port: 8000
Source: 0.0.0.0/0
```

For production, restrict the source instead of exposing the application
to the entire internet.

Application:

``` text
http://<EC2-PUBLIC-IP>:8000
```

Swagger:

``` text
http://<EC2-PUBLIC-IP>:8000/docs
```

------------------------------------------------------------------------

# 🩺 Deployment Health Check

After starting the container, the CI/CD pipeline verifies that:

1.  the Docker container is running,
2.  FastAPI is reachable inside the container,
3.  the application becomes healthy within the retry window,
4.  recent Docker logs are printed if something fails.

Container port:

``` text
8080
```

EC2 host port:

``` text
8000
```

------------------------------------------------------------------------

# 🧪 Demo Scenarios

## Scenario 1 --- Private Knowledge Base

Question:

> How do I connect to the company VPN from home?

Expected:

``` text
Router
 ↓
Private KB
 ↓
Evidence GOOD
 ↓
Generate from Private KB
```

No web search is required.

------------------------------------------------------------------------

## Scenario 2 --- Company Security Policy

Question:

> Can IT support ask me to share my MFA code?

Expected:

``` text
Router
 ↓
Private KB
 ↓
Evidence GOOD
 ↓
Company-policy answer
```

------------------------------------------------------------------------

## Scenario 3 --- Current External Information

Question:

> What is the latest Microsoft Teams outage guidance?

Expected:

``` text
Router
 ↓
Private KB
 ↓
Evidence WEAK
 ↓
Tavily Search
 ↓
Web Evidence GOOD
 ↓
Web-grounded answer
```

------------------------------------------------------------------------

## Scenario 4 --- Query Rewrite

A vague question can produce weak retrieval.

The agent can:

``` text
Weak Retrieval
      ↓
Rewrite Query
      ↓
Retry
      ↓
Evaluate Again
```

A retry guard prevents uncontrolled loops.

------------------------------------------------------------------------

## Scenario 5 --- Direct Conversation

Question:

> Hello!

Expected:

``` text
Router
 ↓
DIRECT
 ↓
Direct Answer
```

This avoids unnecessary vector and web-search calls.

------------------------------------------------------------------------

# 🔍 Observability with LangSmith

LangSmith is used to observe the Agentic RAG workflow.

It can help inspect:

-   routing decisions,
-   retrieval,
-   LLM calls,
-   grading,
-   query rewriting,
-   retries,
-   final answer generation,
-   latency.

This is especially useful for debugging Agentic AI systems because a
final incorrect answer may be caused by retrieval, routing, grading or
generation rather than only by the LLM.

------------------------------------------------------------------------

# 🔒 Security Design

The project includes several security-oriented practices:

-   API keys are stored in environment variables.
-   `.env` should not be committed.
-   Document ingestion is protected with `X-Admin-Key`.
-   Private company knowledge is searched before public web search.
-   Public web fallback is only used when private evidence is
    insufficient.
-   LangSmith provides observability for debugging.
-   Docker isolates the application runtime.

### Production Improvements

For a real enterprise deployment, add:

-   IAM roles instead of long-lived AWS keys,
-   AWS Secrets Manager,
-   HTTPS/ALB,
-   authentication/SSO,
-   least-privilege IAM policies,
-   private networking/VPC,
-   rate limiting,
-   centralized logs,
-   monitoring and alerting,
-   database-backed persistent audit logs.

------------------------------------------------------------------------

# 🛠️ Local Setup

## 1. Clone

``` bash
git clone https://github.com/mdarifraza/Enterprise-IT-Support-Agentic-RAG-Copilot-Evaluated.git
cd Enterprise-IT-Support-Agentic-RAG-Copilot-Evaluated
```

## 2. Create virtual environment

Windows:

``` bash
python -m venv venv
venv\Scripts\activate
```

Linux/macOS:

``` bash
python -m venv venv
source venv/bin/activate
```

## 3. Install dependencies

``` bash
pip install -r requirements.txt
```

## 4. Configure `.env`

Create:

``` text
.env
```

Add your own API credentials and configuration.

## 5. Ingest sample knowledge

``` bash
python ingest_sample_kb.py
```

## 6. Start application

``` bash
python run.py
```

Open:

``` text
http://127.0.0.1:8000
```

Swagger:

``` text
http://127.0.0.1:8000/docs
```

------------------------------------------------------------------------

# 📈 Key Engineering Decisions

### Why Pinecone?

Because enterprise documents need semantic retrieval rather than simple
keyword matching.

### Why LangGraph?

Because the workflow needs explicit state, conditional routing, retries
and controlled agent decisions.

### Why Tavily?

Because the system sometimes needs current public information that is
not present in the private company KB.

### Why OpenAI embeddings?

`text-embedding-3-small` provides semantic embeddings used to represent
documents and queries in vector space.

### Why FastAPI?

It provides a lightweight API layer around the Agentic RAG workflow and
supports REST endpoints and Swagger documentation.

### Why Docker?

It makes the application reproducible across local development and AWS
EC2.

### Why GitHub Actions?

It automates testing, image creation, registry publishing and deployment
after a Git push.

------------------------------------------------------------------------

# 🎯 Interview Explanation --- 60 Seconds

> **"I built an Enterprise IT Support Agentic RAG Copilot using
> LangGraph and FastAPI. The system first routes the user's question and
> retrieves relevant documents from a private Pinecone knowledge base.
> It then grades the retrieved evidence. If the evidence is
> insufficient, the agent falls back to Tavily web search, evaluates the
> web evidence and can rewrite the query and retry. OpenAI is used for
> LLM calls and embeddings, while LangSmith provides observability. I
> also built an evaluation framework using LLM-as-a-Judge metrics such
> as faithfulness, answer relevancy, context precision, context recall,
> answer correctness, route accuracy and source accuracy. The
> application is containerized with Docker and deployed on AWS EC2
> through GitHub Actions CI/CD and Docker Hub."**

------------------------------------------------------------------------

# 🎤 Interview Questions & One-Line Answers

## Agentic RAG

### 1. What is RAG?

**Answer:** RAG retrieves relevant external knowledge and provides it to
an LLM so the model can generate grounded answers.

### 2. What is Agentic RAG?

**Answer:** Agentic RAG adds decision-making, routing, evaluation,
retries and tool selection around the normal RAG pipeline.

### 3. Why did you use Agentic RAG?

**Answer:** To dynamically decide whether to use private knowledge, web
search, query rewriting or direct answering.

### 4. What is the difference between RAG and Agentic RAG?

**Answer:** Normal RAG follows a mostly fixed retrieve-then-generate
flow, while Agentic RAG decides what action to take based on
intermediate results.

### 5. Why LangGraph?

**Answer:** LangGraph provides stateful graphs and conditional edges
that are well suited for multi-step Agentic RAG workflows.

### 6. What is the role of state in LangGraph?

**Answer:** State stores information such as the question, retrieved
documents, grading results, route, source and retry information between
nodes.

### 7. What is routing?

**Answer:** Routing decides whether a user message should be handled
directly or processed through the RAG pipeline.

### 8. Why private KB first?

**Answer:** Enterprise answers should prefer trusted internal policies
over potentially outdated or irrelevant public information.

### 9. Why use Tavily?

**Answer:** Tavily provides web search when the private enterprise
knowledge base lacks sufficient evidence.

### 10. What happens when retrieval is weak?

**Answer:** The system can use web search, grade the result, rewrite the
query and retry under a controlled retry limit.

------------------------------------------------------------------------

## Pinecone & Embeddings

### 11. What is an embedding?

**Answer:** An embedding is a numerical vector representation of text
that captures semantic meaning.

### 12. Why use embeddings?

**Answer:** Embeddings enable semantic similarity search instead of
relying only on exact keyword matching.

### 13. Why Pinecone?

**Answer:** Pinecone provides scalable vector storage and similarity
search for the enterprise knowledge base.

### 14. What is a vector database?

**Answer:** A vector database stores embeddings and efficiently searches
for vectors that are semantically similar to a query.

### 15. What is chunking?

**Answer:** Chunking splits large documents into smaller text units so
relevant sections can be retrieved efficiently.

### 16. Why not embed the entire document?

**Answer:** Smaller chunks improve retrieval precision and fit better
within model context limits.

### 17. What is `text-embedding-3-small`?

**Answer:** It is an OpenAI embedding model used in this project to
create 1536-dimensional document and query vectors.

------------------------------------------------------------------------

## Evaluation

### 18. Why did you build an evaluation framework?

**Answer:** To measure whether the Agentic RAG system produces grounded,
relevant and correct answers instead of relying on subjective testing.

### 19. What is LLM-as-a-Judge?

**Answer:** LLM-as-a-Judge uses an LLM to score generated answers
against defined evaluation criteria and reference information.

### 20. What is faithfulness?

**Answer:** Faithfulness measures whether the generated answer is
supported by the retrieved evidence.

### 21. What is answer relevancy?

**Answer:** Answer relevancy measures how directly the generated
response addresses the user's question.

### 22. What is context precision?

**Answer:** Context precision measures how much of the retrieved context
is actually relevant to the question.

### 23. What is context recall?

**Answer:** Context recall measures whether the retrieved evidence
contains the important information needed for the reference answer.

### 24. What is answer correctness?

**Answer:** Answer correctness measures how closely the generated answer
agrees with the expected reference answer.

### 25. What is route accuracy?

**Answer:** Route accuracy measures whether the agent correctly selected
the expected route such as direct or KB.

### 26. What is source accuracy?

**Answer:** Source accuracy measures whether the agent selected the
correct final information source.

### 27. What is retry count?

**Answer:** Retry count measures how many times the agent rewrote or
retried a query.

### 28. What was your evaluation result?

**Answer:** The committed report contains 12 successful cases, 0% error
rate, 100% faithfulness, 100% answer correctness, 100% route/source
accuracy and an 89.88% overall quality score.

### 29. How do you avoid fake evaluation results?

**Answer:** I generate metrics from the actual evaluation runner and
only report results that exist in the generated evaluation report.

------------------------------------------------------------------------

## FastAPI

### 30. Why FastAPI?

**Answer:** FastAPI provides a fast, lightweight REST API layer with
automatic OpenAPI/Swagger documentation.

### 31. What does `/api/chat` do?

**Answer:** It accepts a user question and executes the Agentic RAG
workflow to return a grounded answer and trace.

### 32. What does `/api/health` do?

**Answer:** It verifies that the application service is running
correctly.

### 33. How is document ingestion protected?

**Answer:** The ingestion endpoint requires the `X-Admin-Key` header.

------------------------------------------------------------------------

## Docker

### 34. Why Docker?

**Answer:** Docker packages the application and dependencies into a
reproducible runtime environment.

### 35. Which port does the container use?

**Answer:** The FastAPI container listens on port 8080.

### 36. Which port did you expose on EC2?

**Answer:** I mapped EC2 host port 8000 to container port 8080 using
`8000:8080`.

### 37. What is the Docker command?

**Answer:**
`docker run -d --restart unless-stopped -p 8000:8080 enterprise-it-support-agent:latest`.

### 38. Why use `--restart unless-stopped`?

**Answer:** It automatically restarts the container after crashes or
EC2/Docker restarts unless it was intentionally stopped.

------------------------------------------------------------------------

## AWS & Deployment

### 39. Where did you deploy the application?

**Answer:** I deployed the Dockerized FastAPI application on an AWS EC2
instance.

### 40. Why EC2?

**Answer:** EC2 provides direct control over the Linux server, Docker
runtime, networking and deployment environment.

### 41. What is Docker Hub doing in your architecture?

**Answer:** Docker Hub acts as the container registry where GitHub
Actions publishes the built application image.

### 42. What triggers deployment?

**Answer:** A push to the `main` branch triggers the GitHub Actions
CI/CD workflow.

### 43. What is a self-hosted GitHub Actions runner?

**Answer:** It is a GitHub Actions runner installed on my EC2 instance
that executes deployment commands directly on that server.

### 44. What happens after `git push`?

**Answer:** GitHub Actions runs CI, builds the Docker image, pushes it
to Docker Hub and then deploys it on the EC2 runner.

### 45. How do you update the running application?

**Answer:** I push the latest code to `main`, and CI/CD automatically
pulls the new Docker image and replaces the old container.

### 46. How do you verify deployment?

**Answer:** The workflow checks container status and performs an
internal FastAPI health check after startup.

### 47. How are secrets handled?

**Answer:** API keys and environment configuration are stored in GitHub
Secrets rather than committed to the repository.

### 48. What happens if the container fails?

**Answer:** The deployment workflow prints the Docker logs and fails the
job so the deployment problem is visible in GitHub Actions.

------------------------------------------------------------------------

## CI/CD

### 49. What is CI?

**Answer:** Continuous Integration automatically validates code and
builds the application after changes are pushed.

### 50. What is CD?

**Answer:** Continuous Deployment automatically releases the validated
application to the target environment.

### 51. Why use GitHub Actions?

**Answer:** GitHub Actions automates the complete build, registry and
deployment pipeline directly from the repository.

### 52. Why use image tags with commit SHA?

**Answer:** SHA-based tags provide immutable version tracking and make
it possible to identify exactly which commit is deployed.

### 53. Why also use the `main` tag?

**Answer:** The `main` tag provides a convenient pointer to the latest
production image.

### 54. What is a deployment health check?

**Answer:** It verifies that the newly started container is running and
that the FastAPI service responds successfully.

### 55. What would you improve in production?

**Answer:** I would add HTTPS, an Application Load Balancer, IAM roles,
Secrets Manager, authentication, monitoring, centralized logging and
private networking.

------------------------------------------------------------------------

# 💡 Strong Resume Points

-   Built an **Agentic RAG IT Support Copilot** using LangGraph,
    FastAPI, OpenAI, Pinecone and Tavily.
-   Implemented **private-KB-first retrieval with evidence grading, web
    fallback, query rewriting and controlled retries**.
-   Built an **LLM-as-a-Judge evaluation framework** covering RAG
    quality, agent routing, source selection, latency and error rate.
-   Achieved **100% faithfulness, 100% answer correctness, 100% route
    accuracy and 100% source accuracy** across the committed 12-case
    evaluation report.
-   Containerized the FastAPI application using **Docker** and deployed
    it to **AWS EC2**.
-   Implemented **GitHub Actions CI/CD with Docker Hub and an EC2
    self-hosted runner** for automated deployment.
-   Added **LangSmith observability** for tracing Agentic RAG decisions
    and LLM calls.

------------------------------------------------------------------------

# 🚀 Future Improvements

``` text
Current
  ↓
Docker + EC2
  ↓
Add HTTPS + ALB
  ↓
Add Authentication / SSO
  ↓
AWS Secrets Manager
  ↓
CloudWatch / Prometheus / Grafana
  ↓
Autoscaling
  ↓
Private VPC Architecture
  ↓
Enterprise Production Deployment
```

------------------------------------------------------------------------

# 📌 Final Project Summary

``` text
User Question
      ↓
FastAPI
      ↓
LangGraph Agent
      ↓
Route
      ↓
Pinecone Private KB
      ↓
Grade Evidence
   ↙          ↘
GOOD          WEAK
 ↓              ↓
Answer       Tavily
                ↓
             Grade
            ↙     ↘
         GOOD     WEAK
           ↓        ↓
        Answer   Rewrite
                    ↓
                  Retry
      ↓
Final Grounded Answer
      ↓
LangSmith Trace
      ↓
Evaluation Metrics
      ↓
Docker
      ↓
Docker Hub
      ↓
GitHub Actions
      ↓
AWS EC2
```

------------------------------------------------------------------------

## 👨‍💻 Author

**Md Arif Raza**

GitHub: https://github.com/mdarifraza

Project:
https://github.com/mdarifraza/Enterprise-IT-Support-Agentic-RAG-Copilot-Evaluated

------------------------------------------------------------------------

## ⭐ Project Goal

This project demonstrates how to move beyond a basic RAG chatbot and
build a complete **enterprise-style Agentic AI system** covering:

**RAG → Agentic Workflow → Evaluation → Observability → API → Docker →
CI/CD → AWS Deployment**
