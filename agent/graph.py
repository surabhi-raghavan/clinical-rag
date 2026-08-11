"""Agentic clinical-guidelines RAG: triage -> retrieve -> grade -> (rewrite|generate).

Adds a safety-first *triage* node ahead of retrieval: questions describing red-flag
symptoms (fever on chemo, chest pain, uncontrolled vomiting, confusion) short-circuit
to an escalation response directing the user to their care team, instead of a normal
generated answer. This mirrors the clinician-alerting pattern from the ROSA
remote-monitoring platform.

The LLM is pluggable: BedrockLLM for real inference (Claude via Bedrock), or any
callable str -> str. Unit tests use a stub so the graph is testable offline.
"""

from __future__ import annotations

import json
from typing import Callable, TypedDict

from langgraph.graph import END, StateGraph

from rag.pipeline import RagIndex

DISCLAIMER = (
    "This is a demo over sample educational documents, not medical advice. "
    "Always follow your own care team's instructions."
)

ESCALATION = (
    "The symptoms described may need urgent attention. Please contact your oncology "
    "care team or emergency services now rather than relying on this assistant. "
    + DISCLAIMER
)


class AgentState(TypedDict, total=False):
    question: str
    query: str
    urgent: bool
    context: list[dict]
    relevant: bool
    rewrites: int
    answer: str


class BedrockLLM:
    """Claude via Bedrock. TODO(you): enable model access in the Bedrock console."""

    def __init__(self, model_id: str = "us.anthropic.claude-haiku-4-5-20251001-v1:0", region: str = "us-east-1"):
        import boto3

        self.client = boto3.client("bedrock-runtime", region_name=region)
        self.model_id = model_id

    def __call__(self, prompt: str) -> str:
        resp = self.client.invoke_model(
            modelId=self.model_id,
            body=json.dumps(
                {
                    "anthropic_version": "bedrock-2023-05-31",
                    "max_tokens": 800,
                    "messages": [{"role": "user", "content": prompt}],
                }
            ),
        )
        payload = json.loads(resp["body"].read())
        return payload["content"][0]["text"]


def build_graph(index: RagIndex, llm: Callable[[str], str], k: int = 4, max_rewrites: int = 1):
    def triage(state: AgentState) -> AgentState:
        verdict = llm(
            "Answer strictly URGENT or ROUTINE. A chemotherapy patient asks the question "
            "below. Classify URGENT if it describes red-flag symptoms happening now "
            "(fever during chemotherapy, chest pain, confusion, vomiting preventing "
            "fluid intake, severe shortness of breath). Classify ROUTINE for general "
            "educational questions about symptoms or management.\n"
            f"Question: {state['question']}"
        )
        return {"urgent": verdict.strip().upper().startswith("URGENT")}

    def escalate(state: AgentState) -> AgentState:
        return {"answer": ESCALATION, "context": []}

    def retrieve(state: AgentState) -> AgentState:
        q = state.get("query") or state["question"]
        hits = index.retrieve(q, k=k)
        return {"context": [{"text": h.text, "source": h.source, "score": h.score} for h in hits]}

    def grade(state: AgentState) -> AgentState:
        ctx = "\n---\n".join(c["text"] for c in state["context"])
        verdict = llm(
            "Answer strictly YES or NO. Can the following context answer the question?\n"
            f"Question: {state['question']}\nContext:\n{ctx}"
        )
        return {"relevant": verdict.strip().upper().startswith("Y")}

    def rewrite(state: AgentState) -> AgentState:
        new_q = llm(
            "Rewrite this search query to retrieve better documents. Return only the query.\n"
            f"Original: {state['question']}"
        )
        return {"query": new_q.strip(), "rewrites": state.get("rewrites", 0) + 1}

    def generate(state: AgentState) -> AgentState:
        ctx = "\n---\n".join(f"[{c['source']}] {c['text']}" for c in state["context"])
        answer = llm(
            "Answer the question using ONLY the context. Cite sources in [brackets]. "
            "If the context is insufficient, say so instead of guessing.\n"
            f"Question: {state['question']}\nContext:\n{ctx}"
        )
        return {"answer": f"{answer}\n\n{DISCLAIMER}"}

    def route_after_triage(state: AgentState) -> str:
        return "escalate" if state["urgent"] else "retrieve"

    def route_after_grade(state: AgentState) -> str:
        if state["relevant"] or state.get("rewrites", 0) >= max_rewrites:
            return "generate"
        return "rewrite"

    g = StateGraph(AgentState)
    g.add_node("triage", triage)
    g.add_node("escalate", escalate)
    g.add_node("retrieve", retrieve)
    g.add_node("grade", grade)
    g.add_node("rewrite", rewrite)
    g.add_node("generate", generate)
    g.set_entry_point("triage")
    g.add_conditional_edges("triage", route_after_triage, {"escalate": "escalate", "retrieve": "retrieve"})
    g.add_edge("retrieve", "grade")
    g.add_conditional_edges("grade", route_after_grade, {"generate": "generate", "rewrite": "rewrite"})
    g.add_edge("rewrite", "retrieve")
    g.add_edge("escalate", END)
    g.add_edge("generate", END)
    return g.compile()
