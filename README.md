# Clinical Guidelines Q&A — Agentic RAG

Safety-first retrieval-augmented generation over oncology symptom-management documents,
extending patterns from the ROSA chemotherapy remote-monitoring platform. An agentic
LangGraph loop routes every question through triage before retrieval:

```
question ──> triage (red-flag symptoms?) ──URGENT──> escalation response (contact care team)
                 │ROUTINE
             retrieve (hybrid BM25 + Bedrock Titan vectors)
                 │
              grade ── context sufficient? ──no──> rewrite query ──> retrieve (again)
                 │yes
             generate (Claude via Bedrock, answers ONLY from context, cites sources,
                       appends a not-medical-advice disclaimer)
```

Stack: LangGraph agent, hybrid BM25/vector retrieval with pluggable AWS Bedrock Titan
embeddings, Claude-via-Bedrock generation, FastAPI service, retrieval eval harness
(hit-rate@k, MRR), pytest unit tests (including the urgent-path short-circuit),
GitHub Actions CI, Docker.

> Demo corpus is general educational content written for this project. Not medical
> advice; not a medical device.

## Run offline (no AWS needed)

```bash
pip install -r requirements.txt
python -m pytest        # 6 tests incl. triage routing
python -m eval.eval     # hit-rate@4 and MRR on the labeled QA set
uvicorn app.main:app --reload
curl -X POST localhost:8000/query -H 'Content-Type: application/json' \
  -d '{"question":"What does CTCAE grade 2 mean?"}'
```

## Run with Bedrock

1. `aws configure`; enable `amazon.titan-embed-text-v2:0` and `anthropic.claude-3-5-haiku-*`
   in the Bedrock console (us-east-1)
2. `RAG_BEDROCK=1 uvicorn app.main:app --reload`

## Docker

```bash
docker build -t clinical-rag . && docker run -p 8000:8000 clinical-rag
```

## Your TODO list before interviews

- [ ] Run everything above; whiteboard the six-node graph from memory
- [ ] Enable Bedrock and compare real generation vs the offline stub
- [ ] Expand the corpus with public patient-education pages, grow eval/qa_set.json,
      and record how hit-rate moves as you tune chunk_size, overlap, k, alpha
- [ ] Push to GitHub so the CI badge is real
- [ ] Stretch: FAISS index for larger corpora, OpenTelemetry tracing per graph node,
      deploy the container to ECS/App Runner
