
from typing import TypedDict, Any

from langgraph.graph import StateGraph, START, END

from app.observability import trace
from app.aws import embed, answer
from app.vector import search
from app.config import settings
from app.guardrails import check_input, check_output


# --------------------------------------------------
# 1. Define Graph State
# --------------------------------------------------

class State(TypedDict, total=False):
    question: str
    principal: Any
    passages: list
    answer: str
    sources: list
    status: str
    history: list


# --------------------------------------------------
# 2. Guard Node - Validate User Input
# --------------------------------------------------

@trace("guard")
def guard(s):
    # Check and validate the user's question.
    return {
        "question": check_input(s["question"])
    }


# --------------------------------------------------
# 3. Retrieve Node - Search Relevant Documents
# --------------------------------------------------

@trace("retrieve")
def retrieve(s):
    p = s["principal"]

    # Include the most recent user question for short follow-ups
    # such as "summarize that".
    prior_questions = [
        m["content"]
        for m in s.get("history", [])
        if m["role"] == "user"
    ]

    # Combine the previous question with the current question
    # to provide context for follow-up queries.
    query = (
        prior_questions[-1] + "\nFollow-up: " + s["question"]
        if prior_questions
        else s["question"]
    )

    # Generate query embedding and search Pinecone.
    # Search is restricted to the user's tenant, groups and subject.
    hits = search(
        p.tenant,
        embed(query),
        p.groups,
        p.subject
    )

    # Keep only results that meet the minimum relevance threshold.
    hits = [
        h
        for h in hits
        if h["score"] >= settings().min_relevance
    ]

    # Prepare source information for the final response.
    sources = [
        {
            "index": i + 1,
            "document_id": h["metadata"].get("document_id", ""),
            "title": h["metadata"].get("title", ""),
            "page": h["metadata"].get("page", 1),
            "excerpt": h["metadata"].get("text", "")[:320]
        }
        for i, h in enumerate(hits)
    ]

    return {
        "passages": hits,
        "sources": sources
    }


# --------------------------------------------------
# 4. Route - Decide Whether Evidence Exists
# --------------------------------------------------

def route(s):
    # If relevant documents are found, generate an answer.
    # Otherwise, return a no-evidence response.
    return "generate" if s["passages"] else "no_evidence"


# --------------------------------------------------
# 5. No Evidence Node - Handle Missing Information
# --------------------------------------------------

@trace("no_evidence")
def no_evidence(s):
    return {
        "answer": (
            "I could not find supporting evidence in documents "
            "you are authorized to access."
        ),
        "status": "no_evidence"
    }


# --------------------------------------------------
# 6. Generate Node - Generate LLM Response
# --------------------------------------------------

@trace("generate")
def generate(s):

    # Combine retrieved document passages into one evidence string.
    # Include source number, document title and page number.
    evidence = "\n\n".join(
        f'[{i + 1}] '
        f'{h["metadata"].get("title", "Document")}, '
        f'page {h["metadata"].get("page", 1)}: '
        f'{h["metadata"].get("text", "")}'
        for i, h in enumerate(s["passages"])
    )

    # Generate an answer using the question, retrieved evidence
    # and previous conversation history.
    return {
        "answer": answer(
            s["question"],
            evidence,
            s.get("history", [])
        ),
        "status": "answered"
    }


# --------------------------------------------------
# 7. Validate Node - Check LLM Output
# --------------------------------------------------

@trace("validate")
def validate(s):
    # Validate the generated answer using output guardrails.
    return {
        "answer": check_output(s["answer"])
    }


# --------------------------------------------------
# 8. Build LangGraph Workflow
# --------------------------------------------------

def make_graph():

    # Create a StateGraph using our custom State definition.
    g = StateGraph(State)

    # Register all processing functions as graph nodes.
    for name, fn in [
        ("guard", guard),
        ("retrieve", retrieve),
        ("no_evidence", no_evidence),
        ("generate", generate),
        ("validate", validate)
    ]:
        g.add_node(name, fn)

    # Define the starting point of the workflow.
    g.add_edge(START, "guard")

    # After input validation, retrieve relevant documents.
    g.add_edge("guard", "retrieve")

    # Choose the next node based on retrieval results.
    g.add_conditional_edges(
        "retrieve",
        route,
        {
            "generate": "generate",
            "no_evidence": "no_evidence"
        }
    )

    # After generating an answer, validate its output.
    g.add_edge("generate", "validate")

    # End the workflow after output validation.
    g.add_edge("validate", END)

    # If no evidence exists, end the workflow directly.
    g.add_edge("no_evidence", END)

    # Compile the graph into an executable workflow.
    return g.compile()


# --------------------------------------------------
# 9. Compile Graph
# --------------------------------------------------

graph = make_graph()


# --------------------------------------------------
# 10. Chat Function - Application Entry Point
# --------------------------------------------------

@trace("chat")
def chat(p, question, history=None):

    # Execute the LangGraph workflow with initial state.
    r = graph.invoke({
        "principal": p,
        "question": question,
        "history": history or []
    })

    # Return only the required response fields.
    return {
        "answer": r["answer"],
        "sources": r.get("sources", []),
        "status": r.get("status", "answered")
    }
