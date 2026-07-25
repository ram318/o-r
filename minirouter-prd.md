# PRD: MiniRouter — A Unified Multi-Provider LLM Gateway

## 1. Purpose & Context

The goal is to understand, by building, how a unified LLM API gateway works under the hood: request normalization across providers, provider adapters, routing/fallback logic, and streaming.

This document is written to be handed directly to an LLM coding assistant to generate a working implementation. It defines scope, architecture, API contracts, and acceptance criteria precisely enough that no additional product decisions should be needed mid-build. Where the LLM must make a small implementation choice not covered here, it should choose the simplest option and note the assumption in a comment.

## 2. Goals

Build a local service, **MiniRouter**, that:

1. Exposes a single, OpenAI-compatible `/v1/chat/completions` endpoint.
2. Accepts a `model` string like `openai/gpt-4o`, `anthropic/claude-sonnet-4-6`, `google/gemini-2.5-pro` and transparently forwards the request to the correct provider's native API.
3. Normalizes each provider's response back into a single consistent response shape (OpenAI's schema).
4. Supports **streaming** responses (SSE) for all three providers.
5. Supports **fallback**: if a request specifies a list of models, MiniRouter tries them in order until one succeeds.
6. Supports a basic **`auto` routing mode**: given a simple heuristic (e.g. prompt length / a "task hint" field), pick a model from a configured pool without the caller specifying one.
7. Tracks **usage** per request (tokens in/out, latency, which model actually served it, estimated cost) in a local SQLite database, queryable via a `/v1/usage` endpoint.
8. Is provider-agnostic in design — adding a 4th provider should require writing one new adapter class and a config entry, touching no core routing code.

## 3. Non-Goals (explicitly out of scope)

To keep this a learning project and not a multi-week product build, the LLM should **not** implement:

- User accounts, multi-tenancy, or authentication beyond a single static API key.
- Billing, credits, payment processing, or per-user rate limiting.
- A model marketplace, pricing comparison UI, or public model catalog beyond a static local config file.
- Edge/global deployment, caching infrastructure, or high-availability concerns.
- A frontend UI (a Postman collection or `curl` examples are sufficient for demoing).
- Real-time provider health monitoring — fallback is purely "did this call fail," not predictive.

## 4. Users & Use Case

Single user (the developer) calling the service locally via `curl`, Postman, or a small test script, to observe:
- How a request gets normalized and routed.
- What happens when a provider errors out and fallback kicks in.
- How streaming differs across providers under the hood, and how it's normalized.
- Where cost/token accounting happens.

## 5. Tech Stack

| Layer | Choice |
|---|---|
| Language | Python 3.11+ |
| Web framework | FastAPI |
| HTTP client (to providers) | `httpx` (async) |
| Server | `uvicorn` |
| Data validation | Pydantic v2 |
| Storage | SQLite via `sqlmodel` (or raw `sqlite3` — LLM's choice) |
| Config | `.env` file + a `models.yaml` catalog file |
| Testing | `pytest` + `pytest-asyncio`, provider calls mocked with `respx` |

## 6. Architecture

```
                     ┌─────────────────────────┐
   Client  ────────▶ │   FastAPI app (main.py)  │
 (curl/Postman)      │  /v1/chat/completions    │
                      │  /v1/models              │
                      │  /v1/usage               │
                      └───────────┬──────────────┘
                                  │
                      ┌───────────▼──────────────┐
                      │      Router layer         │
                      │  - parses `model` field    │
                      │  - resolves fallback chain │
                      │  - resolves `auto` mode    │
                      └───────────┬──────────────┘
                                  │
              ┌───────────────────┼───────────────────┐
              ▼                   ▼                   ▼
     ┌─────────────────┐ ┌─────────────────┐ ┌─────────────────┐
     │ OpenAIAdapter     │ │ AnthropicAdapter │ │ GoogleAdapter    │
     │ implements        │ │ implements        │ │ implements       │
     │ ProviderAdapter    │ │ ProviderAdapter    │ │ ProviderAdapter   │
     └────────┬─────────┘ └────────┬─────────┘ └────────┬─────────┘
              │                    │                    │
              ▼                    ▼                    ▼
        OpenAI API           Anthropic API          Google API

                      ┌───────────────────────────┐
                      │   Usage logger (SQLite)    │
                      │   writes after every call  │
                      └───────────────────────────┘
```

### Key abstraction: `ProviderAdapter`

Every provider implements a common interface so the router never contains provider-specific `if` branches beyond adapter selection:

```python
class ProviderAdapter(Protocol):
    async def chat_completion(self, request: NormalizedRequest) -> NormalizedResponse: ...
    async def chat_completion_stream(self, request: NormalizedRequest) -> AsyncIterator[NormalizedChunk]: ...
```

`NormalizedRequest` / `NormalizedResponse` / `NormalizedChunk` are Pydantic models shaped like OpenAI's schema. Each adapter is responsible for:
- Translating the normalized request into that provider's native request format.
- Calling the provider's API.
- Translating the native response (or native SSE stream) back into the normalized shape.
- Mapping provider-specific errors into a small shared set of exceptions (`ProviderRateLimitError`, `ProviderAuthError`, `ProviderTimeoutError`, `ProviderUnknownError`) so the router can decide fallback behavior generically.

## 7. Model Catalog (`models.yaml`)

A static config file maps routable model IDs to provider + native model name + rough per-token pricing (for the usage/cost estimate only — not real billing):

```yaml
models:
  openai/gpt-4o:
    provider: openai
    native_model: gpt-4o
    input_cost_per_1k: 0.005
    output_cost_per_1k: 0.015

  anthropic/claude-sonnet-4-6:
    provider: anthropic
    native_model: claude-sonnet-4-6
    input_cost_per_1k: 0.003
    output_cost_per_1k: 0.015

  google/gemini-2.5-pro:
    provider: google
    native_model: gemini-2.5-pro
    input_cost_per_1k: 0.00125
    output_cost_per_1k: 0.005

auto_pool:
  - openai/gpt-4o
  - anthropic/claude-sonnet-4-6
  - google/gemini-2.5-pro
```

Provider API keys live in `.env` (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GOOGLE_API_KEY`), never in `models.yaml`.

## 8. API Specification

### 8.1 `POST /v1/chat/completions`

Request body (superset of OpenAI's schema, with two MiniRouter-specific extensions):

```json
{
  "model": "anthropic/claude-sonnet-4-6",
  "models": ["anthropic/claude-sonnet-4-6", "openai/gpt-4o"],
  "messages": [
    {"role": "user", "content": "Explain routing in one sentence."}
  ],
  "stream": false,
  "temperature": 0.7,
  "max_tokens": 500,
  "route": "fallback"
}
```

Rules:
- Exactly one of `model` or `models` must be present.
  - `model: "auto"` → use the auto-routing heuristic (see 8.4) against `auto_pool`.
  - `model: "<id>"` → call that single model, no fallback.
  - `models: [...]` with `"route": "fallback"` → try each in list order until one succeeds; on success, stop and return.
- `stream: true` → response is `text/event-stream`, chunked in OpenAI's SSE delta format, terminated by `data: [DONE]`.
- Non-streaming response mirrors OpenAI's `chat.completion` object shape, with one added field: `"minirouter": {"served_by": "anthropic/claude-sonnet-4-6", "fallback_attempts": ["openai/gpt-4o"], "latency_ms": 812}`.

Response (non-streaming, success):

```json
{
  "id": "chatcmpl-abc123",
  "object": "chat.completion",
  "model": "anthropic/claude-sonnet-4-6",
  "choices": [
    {
      "index": 0,
      "message": {"role": "assistant", "content": "Routing directs each request to the model best suited to serve it."},
      "finish_reason": "stop"
    }
  ],
  "usage": {"prompt_tokens": 12, "completion_tokens": 14, "total_tokens": 26},
  "minirouter": {"served_by": "anthropic/claude-sonnet-4-6", "fallback_attempts": [], "latency_ms": 812}
}
```

Error response, all providers in the fallback chain exhausted:

```json
{
  "error": {
    "type": "all_providers_failed",
    "message": "All 2 models in fallback chain failed.",
    "attempts": [
      {"model": "anthropic/claude-sonnet-4-6", "error_type": "ProviderRateLimitError", "detail": "429 rate limited"},
      {"model": "openai/gpt-4o", "error_type": "ProviderAuthError", "detail": "401 invalid key"}
    ]
  }
}
```

### 8.2 `GET /v1/models`

Returns the contents of `models.yaml` in OpenAI's `/v1/models` list shape (id, owned_by, plus MiniRouter's cost fields as extra attributes).

### 8.3 `GET /v1/usage`

Query params: `since` (ISO date, optional), `model` (optional filter).
Returns aggregated and per-request logs: total requests, total tokens, total estimated cost, broken down by model, plus the raw list of the last N request log rows.

### 8.4 Auto-routing heuristic (kept intentionally simple)

This is a **learning stand-in** for real routing intelligence, not a claim of production-grade sophistication:

- Estimate a rough "complexity score" from: prompt length (tokens), presence of code blocks/fences, and an optional explicit `"task_hint"` field (`"simple" | "reasoning" | "code"`) in the request body.
- Simple heuristic table (documented in code as clearly a toy):
  - `task_hint == "simple"` or prompt < 200 tokens → cheapest model in `auto_pool` (lowest `input_cost_per_1k`).
  - `task_hint == "code"` → prefer whichever pool model is tagged `good_at_code: true` in `models.yaml` (add this optional tag).
  - Otherwise → the middle-cost model, or first in pool if costs tie.
- Log which heuristic branch fired in the `minirouter` response block as `"auto_reason": "..."` for observability — this is the pedagogically interesting part.

## 9. Data Model (SQLite)

Single table `request_log`:

| column | type | notes |
|---|---|---|
| id | integer PK | |
| timestamp | datetime | UTC |
| requested_model | text | what caller asked for (`model` or first of `models`, or `"auto"`) |
| served_by | text | model that actually fulfilled it |
| route_type | text | `single` \| `fallback` \| `auto` |
| fallback_attempts | text (JSON) | list of failed attempts, empty if none |
| prompt_tokens | integer | |
| completion_tokens | integer | |
| estimated_cost_usd | real | computed from `models.yaml` rates |
| latency_ms | integer | |
| status | text | `success` \| `error` |
| error_detail | text nullable | |

## 10. Non-Functional Requirements

- **Timeouts**: each provider call has a configurable timeout (default 30s); on timeout, treat as `ProviderTimeoutError` and proceed to next fallback model if any.
- **Concurrency**: FastAPI async throughout; no blocking calls to provider SDKs (use `httpx.AsyncClient`, or the provider SDK's async client if available).
- **Config validation on startup**: fail fast with a clear error if `models.yaml` references a provider with no matching API key in `.env`.
- **Logging**: structured logs (`structlog` or stdlib `logging` with a JSON formatter) for every request showing routing decision and outcome — this is the main "learning artifact" of running the service, so make it readable.
- **Secrets**: never log API keys or full request/response bodies containing them.

## 11. Testing Requirements

- Unit tests for each adapter's request/response translation, with provider HTTP calls mocked (`respx`) — no real API calls in the test suite.
- Unit tests for the fallback logic: first model fails (mock 429) → second model succeeds → response correctly shows both in `minirouter.fallback_attempts`.
- Unit test for the `auto` heuristic covering all three branches in §8.4.
- One integration-style test hitting the FastAPI app with `TestClient` end-to-end against mocked adapters, for both streaming and non-streaming paths.

## 12. Suggested Build Order (for the LLM)

1. Project scaffold: `pyproject.toml`/`requirements.txt`, folder structure, `.env.example`, `models.yaml`.
2. Define `NormalizedRequest`/`NormalizedResponse`/`NormalizedChunk` Pydantic models and the `ProviderAdapter` protocol + shared exception types.
3. Implement `OpenAIAdapter` end-to-end (non-streaming), verify with a mocked test.
4. Implement `AnthropicAdapter` and `GoogleAdapter` the same way — this proves the abstraction actually generalizes.
5. Add streaming support to all three adapters.
6. Build the router layer: single-model, fallback-chain, and auto modes.
7. Wire up FastAPI routes (`/v1/chat/completions`, `/v1/models`, `/v1/usage`) and the SQLite usage logger.
8. Write the test suite from §11.
9. Write a `README.md` with setup instructions and 3–4 `curl` examples demonstrating: a plain call, a fallback call (force a bad key to show the failover), a streaming call, and an `auto` call.

## 13. Suggested Folder Structure

```
minirouter/
├── app/
│   ├── main.py                 # FastAPI app + routes
│   ├── router.py                # routing/fallback/auto logic
│   ├── models_schema.py         # Normalized* Pydantic models, exceptions
│   ├── adapters/
│   │   ├── base.py              # ProviderAdapter protocol
│   │   ├── openai_adapter.py
│   │   ├── anthropic_adapter.py
│   │   └── google_adapter.py
│   ├── catalog.py                # loads/validates models.yaml
│   └── usage_log.py              # SQLite read/write
├── tests/
│   ├── test_adapters.py
│   ├── test_router.py
│   └── test_api.py
├── models.yaml
├── .env.example
├── requirements.txt
└── README.md
```

## 14. Acceptance Criteria

The build is "done" when:

- [ ] `POST /v1/chat/completions` with `model: "openai/gpt-4o"` returns a normalized response matching §8.1.
- [ ] Same endpoint works identically (from the caller's point of view) when swapping to `anthropic/...` or `google/...` — only the `model` field changes.
- [ ] Streaming works for all three providers and produces valid OpenAI-style SSE chunks.
- [ ] Fallback: deliberately misconfiguring the first model's API key causes MiniRouter to fall through to the second model and still return a 200 with `fallback_attempts` populated.
- [ ] `model: "auto"` returns different `served_by` values for a trivially short prompt vs. one with `task_hint: "code"`, and the response includes `auto_reason`.
- [ ] `GET /v1/usage` shows accurate aggregated token/cost data after a handful of test calls.
- [ ] All tests in §11 pass with `pytest`, with zero real network calls made during the test run.
- [ ] Adding a 4th fake/mock provider requires only: one new adapter file + one `models.yaml` entry — no edits to `router.py`.
