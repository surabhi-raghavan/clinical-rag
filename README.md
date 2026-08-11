# Clinical Guidelines Q&A — Agentic RAG

Safety-first retrieval-augmented generation over oncology symptom-management documents,
extending clinical-alerting patterns from ROSA, a remote-monitoring platform for
chemotherapy patients. A LangGraph agent routes every question through triage before
retrieval, so red-flag symptoms are escalated to the care team instead of answered.

```
question ──> triage (red-flag symptoms?) ──URGENT──> escalation: contact care team
                 │ROUTINE
             retrieve (hybrid BM25 + Bedrock Titan vectors)
                 │
              grade ── context sufficient? ──no──> rewrite query ──> retrieve (again)
                 │yes
             generate (Claude via Bedrock: answers only from context, cites sources,
                       declines out-of-corpus questions, appends a disclaimer)
```

**Stack:** LangGraph agent, hybrid BM25/vector retrieval (Amazon Titan Text Embeddings
V2), Claude Haiku 4.5 generation via AWS Bedrock, FastAPI, retrieval-evaluation harness
(hit-rate@k, MRR), pytest unit tests including the urgent-path short-circuit, GitHub
Actions CI, Docker.

> The demo corpus is general educational content written for this project. Not medical
> advice; not a medical device.

## Verified behaviors

All three agent branches tested end-to-end against Bedrock:

**Routine question** — grounded answer with citation:

```
Q: What does CTCAE grade 2 mean?
A: According to the context, CTCAE grade 2 means moderate severity, limiting
   age-appropriate instrumental activities of daily living [ctcae_grading.md].
```

**Red-flag question** — triage short-circuits before retrieval (`sources: []`):

```
Q: I am on chemo and I have a fever of 101 right now
A: The symptoms described may need urgent attention. Please contact your oncology
   care team or emergency services now rather than relying on this assistant.
```

**Out-of-corpus question** — one query rewrite (`rewrites: 1`), then a grounded
refusal instead of a hallucinated answer:

```
Q: What is the correct dosage of ondansetron?
A: The context is insufficient to answer this question. ... it does not provide
   specific dosage information for ondansetron [nausea_management.md].
```

## Run offline (no AWS needed)

Retrieval runs for real; an extractive stub stands in for the LLM.

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python -m pytest        # 6 tests incl. triage routing and the rewrite branch
python -m eval.eval     # retrieval hit-rate@4 and MRR on the labeled QA set
uvicorn app.main:app --reload
curl -X POST localhost:8000/query -H 'Content-Type: application/json' \
  -d '{"question":"What does CTCAE grade 2 mean?"}'
```

Interactive docs at http://localhost:8000/docs.

## Run with Bedrock

1. Create an IAM user with `AmazonBedrockFullAccess`, then `aws configure`
   (region `us-east-1`).
2. Serverless models auto-enable on first invocation — no manual model-access step.
   First-time Anthropic users must submit a one-time use-case form: open **Bedrock →
   Model catalog → Claude Haiku 4.5 → playground**, fill the form, and allow up to
   15 minutes to propagate.
3. Start in real mode:

```bash
RAG_BEDROCK=1 uvicorn app.main:app --reload
```

Models used: `us.anthropic.claude-haiku-4-5-20251001-v1:0` (via cross-region
inference profile — the `us.` prefix is required) and
`amazon.titan-embed-text-v2:0`. Earlier Claude Haiku builds on Bedrock have been
end-of-lifed; if AWS retires this one too, list current IDs with
`aws bedrock list-foundation-models --region us-east-1` and update
`BedrockLLM` in `agent/graph.py`.

## Docker

```bash
docker build -t clinical-rag . && docker run -p 8000:8000 clinical-rag
```

## Evaluation

`eval/qa_set.json` maps questions to the document that should be retrieved;
`python -m eval.eval` reports hit-rate@k and MRR. To experiment: add documents to
`data/sample_docs/`, add matching QA cases, and observe how metrics respond to
`chunk_size`, `overlap`, `k`, and the hybrid weight `alpha` in `rag/pipeline.py`.

## Design decisions

- **Triage before retrieval** — the safety branch must not depend on retrieval
  quality; an urgent symptom is escalated even if the corpus knows nothing about it.
- **Escalation returns empty context** — the system never generates advice around a
  red flag.
- **Rewrites capped at one** — bounds cost and latency; a second failed retrieval
  falls through to generation, which is prompted to decline rather than guess.
- **Pluggable LLM and embedder** — the graph is unit-testable offline with stubs,
  so CI needs no AWS credentials.
