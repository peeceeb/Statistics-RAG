# Phase 0 — Repository inventory

## Scope and handling

- Read-only inventory; no application, tests, installers, or network calls were run.
- `.env` exists at repository root. Its contents were not opened or copied. [`.env`](../../.env)
- Inventory covers tracked project files and visible top-level directories. Generated local environment/cache directories are noted separately; they were not inspected. [repository root](../../)

## Repository shape

| Area | Observed contents | Evidence |
|---|---|---|
| Frontend | Streamlit entry point, authentication, chat UI/state, frontend settings | [`app.py`](../../app.py:1), [`authentication/`](../../authentication/), [`chat/`](../../chat/), [`config/settings.py`](../../config/settings.py:1) |
| Main backend | FastAPI app, routes, services, repositories, database, auth, and LangGraph agent modules | [`backend/main.py`](../../backend/main.py:4), [`backend/routes/`](../../backend/routes/), [`backend/services/`](../../backend/services/), [`backend/agents/`](../../backend/agents/) |
| Second backend tree | A near-parallel `production_backend/` tree with corresponding app, routes, services, repositories, database, and agents | [`production_backend/main.py`](../../production_backend/main.py:4), [`production_backend/services/`](../../production_backend/services/), [`production_backend/agents/`](../../production_backend/agents/) |
| Ingestion | PDF extraction/chunking and separate internal-document ingestion script | [`ingestion/extract_documents.py`](../../ingestion/extract_documents.py:14), [`ingestion/read_internal.py`](../../ingestion/read_internal.py:9) |
| Retrieval experiments and evaluation | Sparse/hybrid retrieval scripts; evaluation code, datasets, history, and reports | [`scripts/`](../../scripts/), [`benchmarking/evaluation/evaluators/`](../../benchmarking/evaluation/evaluators/), [`benchmarking/evaluation/datasets/`](../../benchmarking/evaluation/datasets/), [`benchmarking/evaluation/reports/`](../../benchmarking/evaluation/reports/) |
| Tests | Authentication and chat authorization tests; chat/persistence integration tests; three unit-named files | [`tests/test_authentication.py`](../../tests/test_authentication.py), [`tests/test_chat_authorization.py`](../../tests/test_chat_authorization.py), [`tests/integration/`](../../tests/integration/), [`tests/unit/`](../../tests/unit/) |
| Data and backups | Internal/external/metadata document directories and PostgreSQL/Qdrant backup directories are present | [`documents/`](../../documents/), [`backups/`](../../backups/) |
| Deployment | Separate backend/frontend Dockerfiles and a Compose file | [`Dockerfile.backend`](../../Dockerfile.backend:2), [`Dockerfile.frontend`](../../Dockerfile.frontend:2), [`docker-compose.yml`](../../docker-compose.yml:1) |

## Languages and framework/dependency versions

- Python is the application language: entry points and service modules are Python files. [`.py` entry point](../../app.py:1), [`backend/main.py`](../../backend/main.py:4)
- The pinned dependency manifest includes FastAPI 0.162.0, LangChain 1.4.7, LangGraph 1.2.19, OpenAI 3.42.1, pypdf 6.21.4, pytest 9.2.0, and Streamlit 1.66.1. [`requirements.txt`](../../requirements.txt:22), [`requirements.txt`](../../requirements.txt:53), [`requirements.txt`](../../requirements.txt:61), [`requirements.txt`](../../requirements.txt:77), [`requirements.txt`](../../requirements.txt:109), [`requirements.txt`](../../requirements.txt:110), [`requirements.txt`](../../requirements.txt:132)
- The root manifest pins versions; `requirements.backup.txt` is also present as a second dependency file. [`requirements.txt`](../../requirements.txt:1), [`requirements.backup.txt`](../../requirements.backup.txt:1)
- Backend/frontend Dockerfiles declare Python 3.14-slim as their base image. [`Dockerfile.backend`](../../Dockerfile.backend:2), [`Dockerfile.frontend`](../../Dockerfile.frontend:2)

## Entry points and operational scripts

| Type | Candidate | Evidence / qualification |
|---|---|---|
| UI | `app.py` configures a Streamlit page and calls authentication/UI modules | [`app.py`](../../app.py:1), [`app.py`](../../app.py:23) |
| HTTP API | `backend/main.py` constructs a FastAPI app and imports the backend chat router | [`backend/main.py`](../../backend/main.py:4), [`backend/main.py`](../../backend/main.py:9) |
| Container API command | Uvicorn runs `backend.main:app` on port 8000 | [`Dockerfile.backend`](../../Dockerfile.backend:20), [`Dockerfile.backend`](../../Dockerfile.backend:22) |
| Container UI command | Streamlit runs `app.py` on port 8501 | [`Dockerfile.frontend`](../../Dockerfile.frontend:15), [`Dockerfile.frontend`](../../Dockerfile.frontend:20) |
| Alternate chat router modules | Root `production_chat.py` and `baseline_chat.py` define chat routers; their active mounting/use was not established in this inventory | [`production_chat.py`](../../production_chat.py:32), [`baseline_chat.py`](../../baseline_chat.py:34) |
| Ingestion | `ingestion/read_internal.py` builds a processor for the internal document directory | [`ingestion/read_internal.py`](../../ingestion/read_internal.py:19), [`ingestion/read_internal.py`](../../ingestion/read_internal.py:21) |
| Retrieval/evaluation utilities | Scripts cover sparse vector creation/verification and dense/hybrid comparisons; evaluator scripts cover retrieval and answer quality | [`scripts/`](../../scripts/), [`benchmarking/evaluation/evaluators/`](../../benchmarking/evaluation/evaluators/) |
| CI/CD and IaC | No CI workflow or IaC file appeared in the tracked-file inventory; Compose is present | [`docker-compose.yml`](../../docker-compose.yml:1) |

## Configuration and environment files

- Present by name: root `.env`, `config/settings.py`, backend and production-backend settings modules, plus `docker-compose.yml`. `.env` values were not read. [`.env`](../../.env), [`config/settings.py`](../../config/settings.py:1), [`backend/config/settings.py`](../../backend/config/settings.py:1), [`production_backend/config/settings.py`](../../production_backend/config/settings.py:1), [`docker-compose.yml`](../../docker-compose.yml:1)
- Compose consumes environment values for PostgreSQL and passes `.env` to the backend container. The inventory does not expose or repeat any values. [`docker-compose.yml`](../../docker-compose.yml:7), [`docker-compose.yml`](../../docker-compose.yml:32)
- No separate `.example` or `.template` environment file was found during the repository inventory. This is an inventory observation, not proof that deployment configuration is absent elsewhere. [root settings module](../../config/settings.py:1), [backend settings module](../../backend/config/settings.py:1)

## Test and documentation footprint

- Test files include authentication, chat authorization, chat service, conversation persistence, three unit-named files, and a captured hybrid retrieval output. [`tests/test_authentication.py`](../../tests/test_authentication.py), [`tests/test_chat_authorization.py`](../../tests/test_chat_authorization.py), [`tests/integration/test_chat_service.py`](../../tests/integration/test_chat_service.py), [`tests/integration/test_conversation_persistence.py`](../../tests/integration/test_conversation_persistence.py), [`tests/hybrid_retrieval_output.txt`](../../tests/hybrid_retrieval_output.txt)
- SME documents now cover phases 0–9; the initial inventory found existing phase 1–4 and 6–7 documents, then later phases added 5, 8, and 9. [`docs/sme/01_architecture.md`](01_architecture.md), [`docs/sme/05_quality_ops.md`](05_quality_ops.md), [`docs/sme/08_sme_pack.md`](08_sme_pack.md), [`docs/sme/09_roadmap.md`](09_roadmap.md)

## Facts vs. open questions

**FACT:** The root UI image and backend image have distinct Docker commands, and the backend command targets `backend.main:app`. [`Dockerfile.frontend`](../../Dockerfile.frontend:20), [`Dockerfile.backend`](../../Dockerfile.backend:24)

**FACT:** Both `backend/` and `production_backend/` contain parallel backend module families. [`backend/`](../../backend/), [`production_backend/`](../../production_backend/)

**INFERENCE:** The `backend/` tree is the Compose/container backend target because the Docker build copies `backend/` and starts `backend.main:app`; whether `production_backend/` is deployed elsewhere is unknown. [`Dockerfile.backend`](../../Dockerfile.backend:20), [`Dockerfile.backend`](../../Dockerfile.backend:24)

### Open Questions

1. Which backend tree is authoritative for development and production: `backend/` or `production_backend/`? The container target points to `backend/`, but no deployment pipeline was found. [`Dockerfile.backend`](../../Dockerfile.backend:20), [`production_backend/main.py`](../../production_backend/main.py:4)
2. What are the supported Python minor versions for local execution? The images select Python 3.14, but no Python version manager or project metadata file was identified. [`Dockerfile.backend`](../../Dockerfile.backend:2)
3. Are `documents/` and backup contents synthetic, sanitized, or production-derived? Only directory names were inventoried; file contents were not inspected. [`documents/`](../../documents/), [`backups/`](../../backups/)
4. Is there an external CI/CD or IaC repository/process not represented in this workspace? No such tracked files appeared in this repository inventory. [repository root](../../)
5. What is the expected local test command and test selection? Test files exist, but tests were not executed per the read-only phase instructions. [`tests/`](../../tests/)
