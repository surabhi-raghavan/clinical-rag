"""FastAPI service exposing the agentic RAG pipeline.

Run offline (BM25 + stub LLM):   uvicorn app.main:app --reload
Run with Bedrock:                RAG_BEDROCK=1 uvicorn app.main:app --reload
"""

from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel

from agent.graph import build_graph
from rag.pipeline import RagIndex

app = FastAPI(title="Clinical Guidelines Q&A (Agentic RAG)", version="0.1.0")

USE_BEDROCK = os.environ.get("RAG_BEDROCK") == "1"

if USE_BEDROCK:
    from agent.graph import BedrockLLM
    from rag.pipeline import BedrockEmbedder

    index = RagIndex(embedder=BedrockEmbedder())
    llm = BedrockLLM()
else:
    # Offline dev mode: BM25-only retrieval, extractive stub "LLM".
    index = RagIndex()

    def llm(prompt: str) -> str:  # type: ignore[misc]
        if prompt.startswith("Answer strictly URGENT or ROUTINE"):
            q = prompt.split("Question:", 1)[-1].lower()
            red_flags = ("fever", "chest pain", "can't keep", "cannot keep", "confusion", "breath")
            return "URGENT" if any(f in q for f in red_flags) else "ROUTINE"
        if prompt.startswith("Answer strictly YES or NO"):
            return "YES"
        # extractive fallback: echo the highest-scored context line
        lines = [l for l in prompt.splitlines() if l and not l.startswith(("Question:", "Answer", "Context"))]
        return (lines[0][:400] + " (offline stub — set RAG_BEDROCK=1 for real generation)") if lines else "No context."


DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "sample_docs"
if DATA_DIR.exists():
    index.ingest_dir(DATA_DIR)

graph = build_graph(index, llm)


class IngestRequest(BaseModel):
    text: str
    source: str = "api"


class QueryRequest(BaseModel):
    question: str


@app.post("/ingest")
def ingest(req: IngestRequest):
    index.ingest_text(req.text, source=req.source)
    index._build()
    return {"chunks": len(index.chunks)}


@app.post("/query")
def query(req: QueryRequest):
    result = graph.invoke({"question": req.question})
    return {
        "answer": result["answer"],
        "sources": sorted({c["source"] for c in result["context"]}),
        "rewrites": result.get("rewrites", 0),
    }


@app.get("/healthz")
def healthz():
    return {"ok": True, "chunks": len(index.chunks), "bedrock": USE_BEDROCK}
