# Phase 4 — Security and governance

Scope: static inventory of selected application control points. A control in a handler is evidence about that code path, not an assertion about a deployed service. No configuration, records, tokens or trace payloads are reproduced here.

## Facts — controls and data boundaries

| Boundary | Observed behavior | Evidence |
|---|---|---|
| Identity (`backend`) | `get_current_user` takes a header, calls `verify_oauth2_token` with an audience, and rejects a missing user identifier before returning identity claims. | `backend/authentication.py:15–44`, `backend/authentication.py:77–95` |
| Caller binding (`backend`) | The chat and conversation-list handlers depend on `get_current_user`, reject a mismatch with the requested user ID, and pass the authenticated ID downstream. The message-list handler also checks the user ID and resolves the conversation for that user before loading messages. | `backend/routes/chat.py:44–67`, `backend/routes/chat.py:109–132`, `backend/routes/chat.py:163–210` |
| Conversation ownership | Reusing a conversation with a different owner raises `PermissionError`. Conversation listing filters by user; single-conversation lookup filters by conversation and user. The lower-level message reader filters by conversation ID, not user ID. | `backend/repositories/conversation_repository.py:20–43`, `backend/repositories/conversation_repository.py:51–89`, `backend/repositories/message_repository.py:43–74` |
| Alternate API | `production_backend` registers a chat router. Its corresponding handlers accept request-supplied user IDs and declare a database dependency rather than the current-user dependency above. Its message handler still looks up the conversation for the supplied ID before reading messages. | `production_backend/main.py:49–49`, `production_backend/routes/chat.py:42–55`, `production_backend/routes/chat.py:94–108`, `production_backend/routes/chat.py:136–170` |
| Document access | The retrieval node calls `search_documents` with the query. That helper calls similarity search with query and result count; neither call passes a caller identity or an explicit document-access filter. | `backend/agents/nodes/retrieval.py:27–33`, `backend/services/retrieval_service.py:163–177` |
| Prompt injection and answer checks | Generation instructions label retrieved context/history untrusted and prohibit following embedded instructions. A separate model validator evaluates evidence support, citations, and hallucination. These are model/prompt controls, not deterministic access control. | `backend/services/llm_service.py:229–261`, `backend/agents/nodes/validation.py:90–117`, `backend/agents/supervisor.py:30–57` |
| Storage and disclosure | Chat processing saves the user query, derives a conversation title from it, and saves the response with sources. The message-list response includes content, role and sources. | `backend/services/chat_service.py:58–77`, `backend/services/chat_service.py:175–188`, `backend/routes/chat.py:206–220` |
| Observability and model boundary | Chat traces include identifiers and query; retrieval traces query/results. The LLM helper states prompt/response content is not sent to Langfuse, but token usage and error status are recorded. Reranker spans include query/source metadata. | `backend/services/chat_service.py:92–120`, `backend/services/retrieval_service.py:163–184`, `backend/services/llm_service.py:50–61`, `backend/services/llm_service.py:83–130`, `backend/services/reranker_service.py:118–139`, `backend/services/reranker_service.py:194–250` |

## Inferences — what these controls establish

- **An owner lookup is not caller authentication.** The alternate API's lookup checks the supplied owner/conversation pair; assurance about who supplied it would require a separate identity control. This is a distinction between handlers, not a finding about external reachability. (`backend/routes/chat.py:167–202`; `production_backend/routes/chat.py:140–163`)
- **Conversation isolation does not establish document isolation.** Conversation ownership is checked in the repository, whereas the visible similarity-search call receives a query and count. A shared corpus and a partitioned corpus would therefore need different governance evidence. (`backend/repositories/conversation_repository.py:71–89`; `backend/services/retrieval_service.py:163–177`)
- **Deleting message content alone may not meet a deletion request.** Query-derived titles and retrieval observations are separate places to assess when defining deletion scope. (`backend/services/chat_service.py:58–77`; `backend/services/retrieval_service.py:163–184`)

## Open questions — evidence needed from control owners

| Question | Why it remains open |
|---|---|
| Which API entry point is deployed, and where is caller identity bound if the alternate router is used? | Both entry points register a router, but the chat handlers use different identity inputs. `backend/main.py:49–49`; `production_backend/main.py:49–49`; `backend/routes/chat.py:44–67`; `production_backend/routes/chat.py:42–55`. |
| Is the searchable corpus approved for every caller, or is document entitlement enforced before search? | The inspected retrieval interface has no caller parameter. `backend/agents/nodes/retrieval.py:27–33`; `backend/services/retrieval_service.py:163–177`. |
| Who may access stored conversations and traces, what is redacted before tracing or model processing, and how are retention and deletion verified for each copy? | The cited sites identify write and processing boundaries, not operational access, retention or deletion policies. `backend/services/chat_service.py:58–77`, `backend/services/chat_service.py:175–181`; `backend/services/retrieval_service.py:163–184`; `backend/services/llm_service.py:67–81`, `backend/services/llm_service.py:287–292`. |
