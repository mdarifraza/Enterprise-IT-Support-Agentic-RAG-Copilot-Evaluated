import logging
from typing import Literal

from langchain_openai import ChatOpenAI
from langsmith import traceable
from langchain_tavily import TavilySearch
from langgraph.graph import StateGraph, START, END

from app.core.config import get_settings
from app.rag.state import AgentState, RouteDecision, EvidenceGrade
from app.rag.vectorstore import get_retriever


logger = logging.getLogger(__name__)
settings = get_settings()

_llm = None
_web_search = None


def llm():
    global _llm

    if _llm is None:
        if not settings.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY is missing")

        _llm = ChatOpenAI(
            model=settings.openai_model,
            temperature=0,
            api_key=settings.openai_api_key,
        )

    return _llm


def web_search_tool():
    global _web_search

    if _web_search is None:
        if not settings.tavily_api_key:
            raise RuntimeError("TAVILY_API_KEY is missing")

        _web_search = TavilySearch(
            tavily_api_key=settings.tavily_api_key,
            max_results=5,
            topic="general",
            include_answer=True,
            include_raw_content=False,
        )

    return _web_search


def add_trace(state: AgentState, message: str):
    return [*state.get("trace", []), message]


# ============================================================
# ROUTER
# ============================================================

def route_question(state: AgentState):
    """
    Route the user question.

    IMPORTANT:
    Any question that MAY require information from an uploaded
    private document should go to KB retrieval.

    DIRECT is ONLY for greetings / thanks / casual conversation.
    """

    router = llm().with_structured_output(
        RouteDecision,
        method="json_mode"
    )

    decision = router.invoke(
        f"""
You are the router for an Enterprise Knowledge Copilot.

Your job is to decide whether the user's question should be
answered from the PRIVATE KNOWLEDGE BASE or directly.

ROUTE = "kb"
Use KB for ANY question that may require information from:
- uploaded PDF documents
- uploaded resumes
- uploaded TXT files
- uploaded Markdown files
- uploaded DOCX files
- company documents
- IT policies
- manuals
- runbooks
- private knowledge
- employee information contained in uploaded documents
- project documentation
- troubleshooting documentation
- VPN documentation
- password/MFA documentation
- laptop/device documentation
- software access documentation
- security documentation
- any indexed private/company document

If you are unsure whether the answer exists in the private KB,
ALWAYS choose "kb".

ROUTE = "direct"
Use DIRECT ONLY when the message is clearly casual conversation,
for example:
- hi
- hello
- hey
- thanks
- thank you
- good morning
- goodbye

Examples:

Question: "Hi"
Route: direct

Question: "Thanks"
Route: direct

Question: "What is my name according to the uploaded resume?"
Route: kb

Question: "What projects are mentioned in my resume?"
Route: kb

Question: "What is my educational qualification?"
Route: kb

Question: "What is the company VPN procedure?"
Route: kb

Question: "How do I reset my company password?"
Route: kb

Question: "What is written in the uploaded PDF?"
Route: kb

Question: "What skills are mentioned in my uploaded document?"
Route: kb

Question: "Tell me about my experience from the uploaded resume."
Route: kb

User Question:
{state["question"]}

Return ONLY valid JSON:

{{"route":"kb"}}

or

{{"route":"direct"}}
"""
    )

    logger.info(
        "Router decision: question=%s route=%s",
        state["question"],
        decision.route,
    )

    return {
        "route": decision.route,
        "trace": add_trace(
            state,
            f"Router → {decision.route.upper()}"
        ),
    }


def route_after_router(
    state: AgentState,
) -> Literal["retrieve_kb", "direct_answer"]:

    if state["route"] == "kb":
        return "retrieve_kb"

    return "direct_answer"


# ============================================================
# PRIVATE KB RETRIEVAL
# ============================================================

def retrieve_kb(state: AgentState):

    docs = get_retriever().invoke(
        state["current_query"]
    )

    logger.info(
        "KB retrieval completed: query=%s chunks=%s",
        state["current_query"],
        len(docs),
    )

    return {
        "kb_docs": docs,
        "trace": add_trace(
            state,
            f"Private KB retrieval → {len(docs)} chunks"
        ),
    }


# ============================================================
# KB EVIDENCE GRADING
# ============================================================

def grade_kb(state: AgentState):

    grader = llm().with_structured_output(
        EvidenceGrade,
        method="json_mode"
    )

    context = "\n\n".join(
        f"Source: {d.metadata.get('source', 'unknown')}\n"
        f"{d.page_content}"
        for d in state["kb_docs"]
    )

    grade = grader.invoke(
        f"""
You are evaluating whether private knowledge-base evidence
is sufficient to answer the user's question.

Question:
{state["question"]}

Private Knowledge Base Evidence:
{context}

Return "good" if the evidence contains enough relevant
information to answer the question confidently.

Return "weak" if the evidence is irrelevant or insufficient.

Return ONLY valid JSON:

{{"grade":"good"}}

or

{{"grade":"weak"}}
"""
    )

    logger.info(
        "KB evidence grade: %s",
        grade.grade,
    )

    return {
        "kb_grade": grade.grade,
        "trace": add_trace(
            state,
            f"KB evidence grade → {grade.grade.upper()}"
        ),
    }


def after_kb(
    state: AgentState,
) -> Literal["generate_from_kb", "search_web"]:

    if state["kb_grade"] == "good":
        return "generate_from_kb"

    return "search_web"


# ============================================================
# WEB SEARCH FALLBACK
# ============================================================

def search_web(state: AgentState):

    result = web_search_tool().invoke(
        {
            "query": state["current_query"]
        }
    )

    lines = []
    citations = []

    if isinstance(result, dict):

        if result.get("answer"):
            lines.append(
                "Search answer: " + result["answer"]
            )

        for item in result.get("results", []):

            title = item.get("title", "")
            url = item.get("url", "")
            content = item.get("content", "")

            lines.append(
                f"Title: {title}\n"
                f"URL: {url}\n"
                f"Content: {content}"
            )

            citations.append(
                {
                    "title": title or url,
                    "url": url,
                    "type": "web",
                }
            )

    else:
        lines.append(str(result))

    return {
        "web_results": "\n\n".join(lines),
        "citations": citations,
        "source_used": "web_search",
        "trace": add_trace(
            state,
            "Web fallback → Tavily search"
        ),
    }


def grade_web(state: AgentState):

    grader = llm().with_structured_output(
        EvidenceGrade,
        method="json_mode"
    )

    grade = grader.invoke(
        f"""
Question:
{state["question"]}

Web Evidence:
{state["web_results"]}

Return "good" if the web evidence is directly relevant
and sufficient.

Otherwise return "weak".

Return ONLY valid JSON:

{{"grade":"good"}}

or

{{"grade":"weak"}}
"""
    )

    return {
        "web_grade": grade.grade,
        "trace": add_trace(
            state,
            f"Web evidence grade → {grade.grade.upper()}"
        ),
    }


def after_web(
    state: AgentState,
) -> Literal[
    "generate_from_web",
    "rewrite_query",
    "insufficient",
]:

    if state["web_grade"] == "good":
        return "generate_from_web"

    if state["retry_count"] < settings.max_retries:
        return "rewrite_query"

    return "insufficient"


# ============================================================
# QUERY REWRITE
# ============================================================

def rewrite_query(state: AgentState):

    rewritten = llm().invoke(
        f"""
Rewrite this question to improve private knowledge-base
retrieval and web search.

Preserve the original intent.

Do not answer the question.

Return ONLY the rewritten query.

Question:
{state["question"]}
"""
    ).content.strip()

    return {
        "current_query": rewritten,
        "retry_count": state["retry_count"] + 1,
        "trace": add_trace(
            state,
            f"Query rewrite → {rewritten}"
        ),
    }


# ============================================================
# GENERATE ANSWER FROM PRIVATE KB
# ============================================================

def generate_from_kb(state: AgentState):

    context = "\n\n".join(
        f"[Source: {d.metadata.get('source', 'unknown')}]\n"
        f"{d.page_content}"
        for d in state["kb_docs"]
    )

    answer = llm().invoke(
        f"""
You are an Enterprise Knowledge Copilot.

Answer the user's question ONLY using the private
knowledge-base evidence below.

Do NOT use outside knowledge.

If the evidence contains the answer, answer directly.

If the answer is not present in the evidence,
say that the information was not found in the
uploaded/private documents.

Do not invent information.

Question:
{state["question"]}

Private Knowledge Base:
{context}
"""
    ).content

    citations = []
    seen = set()

    for d in state["kb_docs"]:

        src = d.metadata.get(
            "source",
            "Private KB"
        )

        if src not in seen:

            seen.add(src)

            citations.append(
                {
                    "title": src.split("/")[-1],
                    "url": "",
                    "type": "private_kb",
                }
            )

    return {
        "answer": answer,
        "source_used": "private_kb",
        "citations": citations,
        "trace": add_trace(
            state,
            "Answer generation → PRIVATE KB"
        ),
    }


# ============================================================
# GENERATE ANSWER FROM WEB
# ============================================================

def generate_from_web(state: AgentState):

    answer = llm().invoke(
        f"""
You are an Enterprise IT Support Copilot.

The private knowledge base did not contain sufficient
evidence.

Answer ONLY using the web evidence below.

Clearly mention that this is external web information
and may require IT validation.

Question:
{state["question"]}

Web Evidence:
{state["web_results"]}
"""
    ).content

    return {
        "answer": answer,
        "source_used": "web_search",
        "trace": add_trace(
            state,
            "Answer generation → WEB SEARCH"
        ),
    }


# ============================================================
# DIRECT RESPONSE
# ============================================================

def direct_answer(state: AgentState):

    answer = llm().invoke(
        f"""
Respond briefly and naturally to this casual message:

{state["question"]}
"""
    ).content

    return {
        "answer": answer,
        "source_used": "direct",
        "trace": add_trace(
            state,
            "Direct response → no retrieval"
        ),
    }


# ============================================================
# INSUFFICIENT EVIDENCE
# ============================================================

def insufficient(state: AgentState):

    return {
        "answer": (
            "I couldn't find enough reliable evidence in "
            "the company knowledge base or external search "
            "to answer confidently. Please contact the IT "
            "help desk or provide more details."
        ),
        "source_used": "insufficient_evidence",
        "trace": add_trace(
            state,
            "Stopped → insufficient reliable evidence"
        ),
    }


# ============================================================
# LANGGRAPH
# ============================================================

def build_graph():

    graph = StateGraph(AgentState)

    nodes = {
        "route_question": route_question,
        "retrieve_kb": retrieve_kb,
        "grade_kb": grade_kb,
        "search_web": search_web,
        "grade_web": grade_web,
        "rewrite_query": rewrite_query,
        "generate_from_kb": generate_from_kb,
        "generate_from_web": generate_from_web,
        "direct_answer": direct_answer,
        "insufficient": insufficient,
    }

    for name, fn in nodes.items():
        graph.add_node(name, fn)

    graph.add_edge(
        START,
        "route_question"
    )

    graph.add_conditional_edges(
        "route_question",
        route_after_router,
        {
            "retrieve_kb": "retrieve_kb",
            "direct_answer": "direct_answer",
        },
    )

    graph.add_edge(
        "retrieve_kb",
        "grade_kb"
    )

    graph.add_conditional_edges(
        "grade_kb",
        after_kb,
        {
            "generate_from_kb": "generate_from_kb",
            "search_web": "search_web",
        },
    )

    graph.add_edge(
        "search_web",
        "grade_web"
    )

    graph.add_conditional_edges(
        "grade_web",
        after_web,
        {
            "generate_from_web": "generate_from_web",
            "rewrite_query": "rewrite_query",
            "insufficient": "insufficient",
        },
    )

    graph.add_edge(
        "rewrite_query",
        "retrieve_kb"
    )

    graph.add_edge(
        "generate_from_kb",
        END
    )

    graph.add_edge(
        "generate_from_web",
        END
    )

    graph.add_edge(
        "direct_answer",
        END
    )

    graph.add_edge(
        "insufficient",
        END
    )

    return graph.compile()


agent_graph = build_graph()


# ============================================================
# PUBLIC ASK FUNCTION
# ============================================================

@traceable(
    name="enterprise_it_support_agent",
    run_type="chain"
)
def ask(question: str):

    initial: AgentState = {
        "question": question,
        "current_query": question,
        "route": "",
        "kb_docs": [],
        "web_results": "",
        "kb_grade": "",
        "web_grade": "",
        "answer": "",
        "source_used": "",
        "retry_count": 0,
        "trace": [],
        "citations": [],
    }

    return agent_graph.invoke(initial)