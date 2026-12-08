# Phase 8 — Enterprise RAG SME pack

**Evidence convention:** FACT describes source code or checked-in configuration; INFERENCE is labeled. Runtime deployment, control-owner, and performance claims remain open unless independently evidenced. The source-tree boundary is the Compose target `backend.main:app`. [Dockerfile.backend:20–24](../../Dockerfile.backend)

## One-page cheat sheet

| Topic | SME summary |
|---|---|
| Runtime shape | Streamlit UI calls a synchronous FastAPI API. The API persists chat state in PostgreSQL and performs graph orchestration in-process; Qdrant is a separate document index. [Architecture map](01_architecture.md:22–26), [request path](01_architecture.md:52–61) |
| Orchestration | LangGraph conditionally routes through query understanding, planning, retrieval, specialist analysis/comparison/summarization, generation, and validation. It is not a fixed linear chain. [graph construction and edges](../../backend/agents/graph.py:237–414), [architecture](01_architecture.md:52–57) |
| Search | Collection configuration selects dense or hybrid retrieval; initial k=20, FlashRank reranks, final context takes five. The visible query path supplies no user/tenant/document ACL filter. [retrieval and generation](03_retrieval_generation.md:7–14), [security review](04_security_governance.md:9–14) |
| Indexing | PDF text extraction only, page-level documents, recursive character chunks (1,000 chars/400 overlap), OpenAI dense embeddings; a separate writer adds BM25 sparse vectors. No deletion reconciliation is visible. [ingestion pipeline](02_ingestion.md:7–30) |
| Answer assurance | Generator is instructed to use numbered evidence; a model-based validator checks structured output. Response source lists contain all unique reranked candidates; they do not prove each claim is cited or supported. [generation and citations](03_retrieval_generation.md:11–14) |
| Identity | The Compose target backend checks Google-token identity and binds chat/history access to the authenticated user. The separate `production_backend` route has different identity handling; deployment selection remains a control-owner question. [security review](04_security_governance.md:9–12), [open questions](04_security_governance.md:23–29) |
| Reliability | Chat is synchronous and non-streaming. Ingestion errors can be printed/omitted; no source deletion reconciliation is visible. [architecture](01_architecture.md:59–61), [ingestion](02_ingestion.md:28–30) |
| Deployment evidence | Checked-in Docker/Compose describe a local stack, not a verified bank deployment. Qdrant is external to Compose. `/health` checks Postgres and Qdrant, not auth or generation. [deployment map](01_architecture.md:63–84), [runbook](06_runbook.md:9–13) |
| Highest-priority controls | Establish retrieval-time document authorization, deterministic ingestion reconciliation, and measurable answer/citation quality gates before expanding use. These priorities are risk inferences, not observed incidents. [risks](07_risks.md:7–10), [roadmap](09_roadmap.md:1) |

## Glossary

| Term | Meaning in this application | Evidence |
|---|---|---|
| Chunk | A page-derived text segment sent to embeddings/indexing with source metadata and a `chunk_id`. | [ingestion](02_ingestion.md:18–21) |
| Dense vector | Embedding of chunk text; the writer and retrieval configuration name `text-embedding-3-large`. | [ingestion](02_ingestion.md:13), [retrieval](03_retrieval_generation.md:9) |
| Sparse vector | BM25-style sparse representation produced by `FastEmbedSparse` in the hybrid writer. | [ingestion](02_ingestion.md:13) |
| Hybrid retrieval | Dense and sparse Qdrant prefetches fused by the adapter; configured if collection exposes a sparse vector. | [retrieval](03_retrieval_generation.md:9) |
| Reranking | FlashRank orders initial retrieved chunks for final selection; not a hard relevance threshold. | [retrieval](03_retrieval_generation.md:10) |
| Top-k | Number of initial search results; here k=20 before reranking. | [retrieval](03_retrieval_generation.md:9) |
| Grounding validation | A second model call returns structured verdict fields about answer support; it is not deterministic span-level entailment. | [retrieval](03_retrieval_generation.md:12) |
| Point ID | Qdrant primary identifier for a stored vector; distinct from `chunk_id` metadata. | [ingestion](02_ingestion.md:14), [replay semantics](02_ingestion.md:27) |
| Langfuse observation | Instrumentation around retrieval/model/node operations. Payload destination and retention require deployment evidence. | [quality/ops](05_quality_ops.md:26–29) |
| Abstention | Instructions and fallback behavior for insufficient evidence or failed validation; zero hits do not force a pre-generation block. | [retrieval/generation](03_retrieval_generation.md:13) |

## How one request flows

1. **Authenticate and submit:** the Streamlit frontend checks login and sends a synchronous HTTP request with identity information to the FastAPI route. [architecture](01_architecture.md:22–24), [retrieval/generation](03_retrieval_generation.md:14)
2. **Authorize chat ownership and persist the user turn:** the API binds the caller to the requested user/conversation, loads recent history, then saves the new user message before inference. [security](04_security_governance.md:9–11), [architecture](01_architecture.md:54)
3. **Classify and route:** query understanding classifies intent/complexity and the supervisor may plan specialist tasks. This does not produce a rewritten retrieval query. [retrieval/generation](03_retrieval_generation.md:7–8)
4. **Retrieve and rerank:** collection configuration chooses dense or hybrid search. The original query retrieves up to 20 chunks, which FlashRank reorders and reduces to five. No document entitlement filter is visible at this call boundary. [retrieval/generation](03_retrieval_generation.md:8–10), [security](04_security_governance.md:13)
5. **Synthesize and validate:** specialist findings and chunks enter the generation prompt; the validator evaluates the draft, and the graph may retry generation. [architecture](01_architecture.md:55–56), [retrieval/generation](03_retrieval_generation.md:11–13)
6. **Persist and return:** chat service stores the assistant answer and source metadata; UI renders returned answer and sources. Returned sources are candidates, not a claim-level citation proof. [architecture](01_architecture.md:57), [retrieval/generation](03_retrieval_generation.md:12)

## 25 likely architect, auditor, or stakeholder questions

| # | Question | Evidence-based answer |
|---:|---|---|
| 1 | What is the deployed entry point evidenced by this repo? | Compose backend image launches `backend.main:app`; this proves the repository-declared target only, not the live bank deployment. [Dockerfile.backend:20–24](../../Dockerfile.backend) |
| 2 | Is `production_backend/` the production runtime? | Not established. The directory has parallel modules; the Docker image copies `backend/`. Deployment/release evidence is open. [inventory](00_inventory.md:55–64), [Dockerfile.backend:20–24](../../Dockerfile.backend) |
| 3 | Does chat stream tokens? | Not on the inspected UI path; it waits for an HTTP JSON response. [retrieval/generation](03_retrieval_generation.md:14) |
| 4 | Is orchestration a fixed chain? | No. The compiled graph conditionally routes through supervisor and specialist nodes. [architecture](01_architecture.md:55–56) |
| 5 | Does the system rewrite or expand user queries for search? | No query rewrite/expansion is visible; search and rerank use the original stripped user query. [retrieval/generation](03_retrieval_generation.md:8) |
| 6 | Is retrieval dense, sparse, or hybrid? | Dense or hybrid depending on collection vector configuration. A separate script writes BM25 sparse vectors. [retrieval/generation](03_retrieval_generation.md:9), [ingestion](02_ingestion.md:13) |
| 7 | What are retrieval and final context counts? | Initial k=20; reranked final selection is five, with deduplication after top-five selection and no refill. [retrieval/generation](03_retrieval_generation.md:9–10) |
| 8 | Is document-level authorization enforced in retrieval? | No caller identity or explicit entitlement filter is passed in the inspected search path. [security](04_security_governance.md:13), [retrieval service](../../backend/services/retrieval_service.py:163–177) |
| 9 | Are conversations user-isolated? | The selected backend route checks authenticated user identity and repository queries bind conversations to users. The alternate route needs separate deployment/identity confirmation. [security](04_security_governance.md:9–12) |
| 10 | How are PDFs parsed? | `PdfReader` extracts page text; no OCR/layout/table reconstruction is configured in the reviewed ingestion path. [ingestion](02_ingestion.md:18) |
| 11 | What is the chunking strategy? | Recursive character splitting, 1,000 characters with 400 target overlap, per page. [ingestion](02_ingestion.md:19) |
| 12 | Does re-running ingestion replace the corpus? | No replacement/deletion reconciliation is visible; dense replay can create new IDs, while hybrid IDs depend on stable inputs. [ingestion](02_ingestion.md:27–30) |
| 13 | How are source deletions handled? | Neither reviewed writer removes stale points. [ingestion](02_ingestion.md:28) |
| 14 | Are citations strictly enforced? | Prompts request numbered sources and a model validator checks structured output, but output source lists are candidates and no deterministic claim-to-span binding is shown. [retrieval/generation](03_retrieval_generation.md:12) |
| 15 | What happens with no retrieval results? | Generation still runs with a placeholder and abstention instruction; there is no mandatory pre-generation refusal. [retrieval/generation](03_retrieval_generation.md:13) |
| 16 | What happens if validation rejects an answer? | Graph can retry generation up to two times after the first draft, then use a refusal fallback. [retrieval/generation](03_retrieval_generation.md:13) |
| 17 | What data is persisted? | User and assistant messages, query-derived conversation title, and serialized source data are stored in the chat path. [security](04_security_governance.md:14) |
| 18 | Do traces contain sensitive data? | Retrieval observation records query/result inputs and output; exact runtime payload, access, redaction, and retention remain open. [quality/ops](05_quality_ops.md:26–29) |
| 19 | What evaluation exists? | Retrieval metrics include Precision@K, Recall@K, reciprocal rank, nDCG; an answer-quality evaluator and report artifacts also exist, but execution/results were not verified here. [quality/ops](05_quality_ops.md:17–21) |
| 20 | Are tests a release gate? | No checked-in CI/release-gate evidence was identified. Unit auth tests exist; integration tests perform external/data writes and print content. [inventory](00_inventory.md:39–40), [quality/ops](05_quality_ops.md:13–16) |
| 21 | What does `/health` guarantee? | It probes PostgreSQL and Qdrant and returns unhealthy status if checks fail; it does not test auth or model generation. [runbook](06_runbook.md:11) |
| 22 | Is rate limiting configured? | No rate-limiting control was identified in the inspected source inventory; external gateway policy is unknown. [quality/ops](05_quality_ops.md:37–42) |
| 23 | What are the measured latency/cost SLOs? | None established by static inspection. Evaluator times retrieval/reranking only; production p95 and cost remain open. [quality/ops](05_quality_ops.md:23–24) |
| 24 | Can we safely restore database and index state? | The repository has backup directories and a proposed runbook, but no verified paired restore drill, RPO/RTO, or ownership evidence. [runbook](06_runbook.md:22–28) |
| 25 | What should be fixed first? | Establish retrieval-time entitlement filtering, reliable ingestion reconciliation, and answer/citation release evaluation; sequence with the roadmap and control-owner approvals. [risks](07_risks.md:7–10), [roadmap](09_roadmap.md:1) |

## Consolidated Open Questions

1. **Release/runtime:** which backend tree, image digest, configuration, and deployment manifest identify the live service? [inventory](00_inventory.md:61–66), [architecture](01_architecture.md:86–91)
2. **Authorization:** is the corpus uniformly visible to every authenticated user, or where are source entitlements enforced before model exposure? [security](04_security_governance.md:23–29)
3. **Ingestion ownership:** who runs each writer, owns stable document IDs, reconciles deletes/edits, and attests corpus completeness? [ingestion](02_ingestion.md:32–37)
4. **Quality gate:** which dataset, answer/citation measures, thresholds, and review owners gate each change? [quality/ops](05_quality_ops.md:39–43)
5. **Data governance:** what are model and telemetry endpoints/regions, trace redaction/access/retention, and deletion propagation? [security](04_security_governance.md:25–29), [quality/ops](05_quality_ops.md:26–29)
6. **Operations:** what measured SLOs, concurrency limits, rate limits, rollback process, RPO/RTO, and restore evidence are approved? [quality/ops](05_quality_ops.md:39–43), [runbook](06_runbook.md:24–30)
