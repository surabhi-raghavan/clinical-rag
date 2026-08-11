"""RAG pipeline: chunking, hybrid retrieval (BM25 + optional vector), and answer assembly.

Embeddings are pluggable. Out of the box the pipeline runs fully offline with BM25.
Wire in Bedrock Titan embeddings (see BedrockEmbedder) for dense retrieval once
AWS credentials are configured.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import numpy as np
from rank_bm25 import BM25Okapi


# ---------------------------------------------------------------- chunking

def chunk_text(text: str, chunk_size: int = 500, overlap: int = 100) -> list[str]:
    """Split text into overlapping word-window chunks.

    Sentence-aware splitting: prefer to break on sentence boundaries so chunks
    stay coherent for both retrieval and generation.
    """
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0
    for sent in sentences:
        words = sent.split()
        if current_len + len(words) > chunk_size and current:
            chunks.append(" ".join(current))
            # keep tail for overlap
            tail = " ".join(current).split()[-overlap:]
            current = [" ".join(tail)] if tail else []
            current_len = len(tail)
        current.append(sent)
        current_len += len(words)
    if current:
        chunks.append(" ".join(current))
    return [c for c in chunks if c.strip()]


# ---------------------------------------------------------------- embedders

class BedrockEmbedder:
    """Amazon Titan text embeddings via Bedrock. Requires AWS credentials.

    TODO(you): configure `aws configure` / env vars, then pass this to RagIndex.
    """

    def __init__(self, model_id: str = "amazon.titan-embed-text-v2:0", region: str = "us-east-1"):
        import boto3  # deferred so offline mode needs no AWS

        self.client = boto3.client("bedrock-runtime", region_name=region)
        self.model_id = model_id

    def __call__(self, texts: list[str]) -> np.ndarray:
        vecs = []
        for t in texts:
            resp = self.client.invoke_model(
                modelId=self.model_id,
                body=json.dumps({"inputText": t[:8000]}),
            )
            payload = json.loads(resp["body"].read())
            vecs.append(payload["embedding"])
        return np.array(vecs, dtype=np.float32)


# ---------------------------------------------------------------- index

@dataclass
class RetrievedChunk:
    text: str
    source: str
    score: float


@dataclass
class RagIndex:
    """Hybrid index: BM25 always; dense vectors when an embedder is supplied."""

    embedder: Optional[Callable[[list[str]], np.ndarray]] = None
    chunks: list[str] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)
    _bm25: Optional[BM25Okapi] = None
    _dense: Optional[np.ndarray] = None

    def ingest_dir(self, path: str | Path) -> int:
        for p in sorted(Path(path).glob("**/*")):
            if p.suffix.lower() in {".txt", ".md"}:
                self.ingest_text(p.read_text(encoding="utf-8"), source=p.name)
        self._build()
        return len(self.chunks)

    def ingest_text(self, text: str, source: str = "inline") -> None:
        for c in chunk_text(text):
            self.chunks.append(c)
            self.sources.append(source)

    def _build(self) -> None:
        if not self.chunks:
            raise ValueError("No chunks ingested")
        self._bm25 = BM25Okapi([c.lower().split() for c in self.chunks])
        if self.embedder is not None:
            dense = self.embedder(self.chunks)
            self._dense = dense / (np.linalg.norm(dense, axis=1, keepdims=True) + 1e-9)

    def retrieve(self, query: str, k: int = 4, alpha: float = 0.5) -> list[RetrievedChunk]:
        """Hybrid retrieval. alpha weights dense vs BM25 when both are available."""
        if self._bm25 is None:
            self._build()
        bm25_scores = np.array(self._bm25.get_scores(query.lower().split()))
        if bm25_scores.max() > 0:
            bm25_scores = bm25_scores / bm25_scores.max()
        scores = bm25_scores
        if self._dense is not None and self.embedder is not None:
            q = self.embedder([query])
            q = q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-9)
            dense_scores = (self._dense @ q.T).ravel()
            dense_scores = (dense_scores + 1) / 2  # cosine -> [0,1]
            scores = alpha * dense_scores + (1 - alpha) * bm25_scores
        top = np.argsort(scores)[::-1][:k]
        return [
            RetrievedChunk(text=self.chunks[i], source=self.sources[i], score=float(scores[i]))
            for i in top
        ]
