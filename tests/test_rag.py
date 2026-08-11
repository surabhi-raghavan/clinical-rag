"""Unit tests: chunking, retrieval, triage safety routing, and the full agent graph."""
import numpy as np
from rag.pipeline import RagIndex, chunk_text
from agent.graph import build_graph, ESCALATION


def make_index():
    idx = RagIndex()
    idx.ingest_dir("data/sample_docs")
    return idx


def routine_stub(prompt):
    if prompt.startswith("Answer strictly URGENT or ROUTINE"):
        return "ROUTINE"
    if prompt.startswith("Answer strictly YES or NO"):
        return "YES"
    if prompt.startswith("Rewrite"):
        return "rewritten query"
    return "Grounded answer [ctcae_grading.md]"


def test_chunking_overlap():
    text = ". ".join(f"Sentence number {i}" for i in range(400)) + "."
    chunks = chunk_text(text, chunk_size=100, overlap=20)
    assert len(chunks) > 1
    assert all(len(c.split()) <= 140 for c in chunks)


def test_bm25_retrieval_ranks_relevant_doc_first():
    idx = make_index()
    hits = idx.retrieve("CTCAE grade severity adverse events", k=3)
    assert hits[0].source == "ctcae_grading.md"


def test_hybrid_with_fake_embedder():
    fake = lambda texts: np.random.RandomState(0).rand(len(texts), 8).astype("float32")
    idx = RagIndex(embedder=fake)
    idx.ingest_dir("data/sample_docs")
    assert len(idx.retrieve("fatigue management", k=2)) == 2


def test_routine_question_gets_grounded_answer():
    graph = build_graph(make_index(), routine_stub)
    out = graph.invoke({"question": "What does CTCAE grade 2 mean?"})
    assert "Grounded answer" in out["answer"]
    assert any(c["source"] == "ctcae_grading.md" for c in out["context"])


def test_urgent_question_short_circuits_to_escalation():
    def stub(prompt):
        if prompt.startswith("Answer strictly URGENT or ROUTINE"):
            return "URGENT"
        raise AssertionError("urgent path must not retrieve or generate")

    graph = build_graph(make_index(), stub)
    out = graph.invoke({"question": "I'm on chemo and have a fever of 101 right now"})
    assert out["answer"] == ESCALATION
    assert out["context"] == []


def test_agent_rewrites_when_context_irrelevant():
    def stub(prompt):
        if prompt.startswith("Answer strictly URGENT or ROUTINE"):
            return "ROUTINE"
        if prompt.startswith("Answer strictly YES or NO"):
            return "NO"
        if prompt.startswith("Rewrite"):
            return "ctcae grading"
        return "answer"

    graph = build_graph(make_index(), stub, max_rewrites=1)
    out = graph.invoke({"question": "zzz nonsense"})
    assert out.get("rewrites", 0) == 1
