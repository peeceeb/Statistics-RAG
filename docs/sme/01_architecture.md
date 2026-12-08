# Phase 1 — Architecture map

**Scope:** the checked-in Compose deployment and the code its images launch. **FACT** means declared in source, not observed in a running environment. **INFERENCE** is marked explicitly. The three diagrams summarize the cited evidence below them; arrows denote dependencies or calls, not verified network reachability.

## 1. System context

```mermaid
flowchart LR
  U[User in browser] --> R[Enterprise RAG: Streamlit + FastAPI]
  R -->|sign-in and user identity verification| ID[Google identity]
  R -->|conversation and message records| DB[(PostgreSQL)]
  R -->|search chunks| Q[(Qdrant)]
  R -->|query embedding and model calls| M[OpenAI client APIs]
  R -.->|instrumentation| T[Langfuse SDK; destination unverified]
  D[PDF files] --> J[Separate ingestion process]
  J -->|embed chunks| M
  J -->|index chunks| Q
```

| Boundary | FACT and source |
|---|---|
| User → UI → API | Streamlit gates the page, then renders chat. It is the **frontend server**, not browser code, that constructs authenticated HTTP requests and reads JSON responses. [app.py, lines 24–52](../../app.py); [chat/response_service.py, lines 12–74 and 103–156](../../chat/response_service.py). |
| Identity | The UI calls Streamlit login and obtains the user's ID token; the backend verifies a Google ID token. The frontend has a separate conditional service-token path; service identity is not a substitute for the end user's identity. [authentication/auth_service.py, lines 12–17 and 43–59](../../authentication/auth_service.py); [chat/response_service.py, lines 12–43](../../chat/response_service.py); [backend/authentication.py, lines 15–50 and 82–95](../../backend/authentication.py). |
| Conversation store vs. retrieval store | Conversation/message repositories write SQLAlchemy entities; document retrieval uses a Qdrant vector store. These are separate data paths, not alternative stores for the same request state. [backend/database/models.py, lines 20–60](../../backend/database/models.py); [backend/repositories/conversation_repository.py, lines 10–48](../../backend/repositories/conversation_repository.py); [backend/repositories/message_repository.py, lines 8–43](../../backend/repositories/message_repository.py); [backend/services/retrieval_service.py, lines 119–186](../../backend/services/retrieval_service.py). |
| Model and telemetry boundaries | Retrieval constructs an OpenAI embeddings client; generation uses the OpenAI Responses API inside a Langfuse observation. This establishes client interfaces, **not** the actual endpoint, trace destination, residency, or delivery of traces. [backend/services/retrieval_service.py, lines 43–72 and 119–155](../../backend/services/retrieval_service.py); [backend/services/llm_service.py, lines 23–43 and 64–83](../../backend/services/llm_service.py). |
| Offline input | The ingestion driver batches PDFs, processes chunks, then passes documents and an embedding client to Qdrant indexing. There is also a separate sparse-ingestion script. Neither is a Compose service. [ingestion/read_internal.py, lines 32–67 and 91–99](../../ingestion/read_internal.py); [scripts/ingest_sparse.py, lines 79–90 and 130–165](../../scripts/ingest_sparse.py); [docker-compose.yml, lines 2–63](../../docker-compose.yml). |

## 2. Container and component view

```mermaid
flowchart TB
  subgraph UI[Streamlit process]
    V[Chat view / sidebar] --> S[UI session state]
    V --> H[HTTP client]
  end
  subgraph API[FastAPI process]
    R[Chat router + identity and DB dependencies] --> C[Chat service]
    R -->|history reads| P[Conversation and message repositories]
    C --> P
    C -->|invoke and wait| G[Compiled LangGraph / supervisor]
    G -->|retrieval node| E[Embedding + Qdrant search]
    E --> F[FlashRank in process]
    G -->|generation and validation nodes| L[Traced model client]
  end
  H -->|POST query / GET history| R
  P --> DB[(PostgreSQL)]
  E --> Q[(Qdrant)]
  E --> M[Model provider]
  L --> M
```

**FACT — request timeline:**

1. **Before inference:** the ordinary `def` query handler receives identity and DB dependencies, checks the requested user, and calls the chat service. The service obtains the conversation, reads previous messages and saves the user turn **before** invoking the graph. [backend/routes/chat.py, lines 44–74](../../backend/routes/chat.py); [backend/services/chat_service.py, lines 27–76 and 93–105](../../backend/services/chat_service.py).
2. **Orchestration is conditional, not a fixed chain:** query understanding leads to the supervisor; planning and retrieval return to it. Analysis, comparison and summarization can return to the supervisor or go to generation. Generation leads to validation, then back to the supervisor, which can finish or route again. These are compiled nodes in the backend, not independent worker services. [backend/agents/graph.py, lines 237–309 and 317–414](../../backend/agents/graph.py).
3. **Retrieval boundary:** the retrieval node calls search then reranking. Store setup inspects collection configuration and selects hybrid or dense retrieval; the reranker invokes a local ranker object. Generation and validation each call the traced model wrapper. [backend/agents/nodes/retrieval.py, lines 30–38](../../backend/agents/nodes/retrieval.py); [backend/services/retrieval_service.py, lines 61–85 and 119–179](../../backend/services/retrieval_service.py); [backend/services/reranker_service.py, lines 20–31 and 107–132](../../backend/services/reranker_service.py); [backend/agents/nodes/response_generation.py, lines 60–65 and 172–182](../../backend/agents/nodes/response_generation.py); [backend/agents/nodes/validation.py, lines 54–56 and 173–215](../../backend/agents/nodes/validation.py).
4. **Return path:** the service assembles source records and saves the assistant message; the route returns a structured response. The UI waits for `requests.post`, parses JSON, then renders the answer and sources. History GETs instead use the repositories without invoking the graph. [backend/services/chat_service.py, lines 129–188](../../backend/services/chat_service.py); [backend/routes/chat.py, lines 62–74, 109–141 and 163–217](../../backend/routes/chat.py); [chat/response_service.py, lines 65–77](../../chat/response_service.py); [chat/chat_interface.py, lines 105–159](../../chat/chat_interface.py).

**FACT — sync vs. concurrent:** the query call chain uses synchronous HTTP, a synchronous route, `agent_graph.invoke`, and a non-streaming JSON return to this UI. A separate ingestion path uses a thread pool for PDF loading; that is not an asynchronous chat job. [chat/response_service.py, lines 65–74](../../chat/response_service.py); [backend/routes/chat.py, lines 44–74](../../backend/routes/chat.py); [backend/services/chat_service.py, lines 93–105](../../backend/services/chat_service.py); [ingestion/extract_documents.py, lines 58–64](../../ingestion/extract_documents.py).

**INFERENCE — latency and failure boundary:** retrieval and model calls on the selected graph route contribute to user-visible latency. A failure after the user-message commit but before the assistant-message save can leave an unmatched user turn; the two writes are not one atomic exchange. This is a consequence of call/commit order, not an observed incident. [backend/services/chat_service.py, lines 58–76, 93–105 and 175–188](../../backend/services/chat_service.py); [backend/repositories/message_repository.py, lines 8–40](../../backend/repositories/message_repository.py).

## 3. Deployment topology — repository-defined Compose stack

```mermaid
flowchart LR
  B[Host browser] -->|loopback 8501| UI
  A[Host DB client] -->|loopback 5433 to 5432| PG
  subgraph APP[Compose app_network]
    UI[Streamlit container] -->|HTTP 8000| API[Uvicorn / FastAPI container]
    API --> PG[(PostgreSQL 18 container)]
  end
  PG --> VOL[(Named Postgres volume)]
  API -->|second network attachment| N[External Qdrant network]
  N --> Q[(Expected Qdrant endpoint; not defined here)]
```

| Deployment question | FACT and source |
|---|---|
| What actually boots? | Both images use Python 3.14 slim. The frontend image launches Streamlit with `app.py`; the backend image copies `backend/` and launches `backend.main:app`, **not** `production_backend.main:app`. [Dockerfile.frontend, lines 2–22](../../Dockerfile.frontend); [Dockerfile.backend, lines 2–24](../../Dockerfile.backend); [docker-compose.yml, lines 25–32 and 46–55](../../docker-compose.yml). |
| What is exposed and ordered? | UI and PostgreSQL publish loopback ports. The backend has no Compose host-port mapping; it joins both networks. Its startup depends on PostgreSQL health; the frontend depends on the backend without an equivalent readiness condition. Qdrant's network is declared external. [docker-compose.yml, lines 3–23, 25–44 and 46–73](../../docker-compose.yml). |
| Which state is local? | Streamlit holds UI conversation selection and loaded messages in session state. PostgreSQL mounts a named data volume and a separate read-only backup directory. These are distinct from the Qdrant index. [chat/chat_state.py, lines 7–36 and 55–96](../../chat/chat_state.py); [docker-compose.yml, lines 11–16 and 64–73](../../docker-compose.yml); [backend/services/retrieval_service.py, lines 155–179](../../backend/services/retrieval_service.py). |
| Which services are *not* declared? | Compose defines PostgreSQL, backend and frontend only. It does not provision a queue/broker, scheduler, shared cache, object store, Langfuse server, model server or Qdrant server. This is a statement about this manifest, not the bank's infrastructure. [docker-compose.yml, lines 2–73](../../docker-compose.yml). |
| Is there a cloud variant? | There are conditional frontend service-identity and backend Cloud SQL connector paths. Their presence does **not** establish which production topology, if any, uses them. [chat/response_service.py, lines 12–43](../../chat/response_service.py); [backend/database/connection.py, lines 13–30 and 32–69](../../backend/database/connection.py). |

## Open Questions

- What deployment manifest or release record identifies the live service, replicas, ingress and identity policy? The Dockerfiles establish only these image entry points.
- Who provisions Qdrant and runs ingestion, and how do indexed collections move between environments? An external network declaration does not establish ownership or refresh cadence.
- Which model and telemetry endpoints, regions and egress controls are approved and active? Client construction and instrumentation do not prove runtime settings.
- Are object storage, a queue or a shared cache supplied outside Compose? No such component is assumed in the diagrams.
