# Estate AI — Architecture

How the system is put together, component by component, and the reasoning behind
each choice. For installation and day-to-day commands see [the README](../README.md);
this document does not repeat them.

**Audience:** engineers working on the codebase, and reviewers deciding whether to
trust it with a brokerage's data.

---

## 1. Context and goals

Estate AI is a multi-tenant backend for real estate agencies. One deployment serves
many brokerages, each with their own listings, leads, staff, WhatsApp number and
documents. Four things are automated:

| Capability | Who it serves |
|---|---|
| Buyer assistant | buyers and tenants, on the website and WhatsApp |
| Lead qualification and visit booking | inbound enquirers on any channel |
| Owner intake | people who want to list a property |
| Document intelligence | staff checking sale deeds, leases and RERA certificates |

### Goals

1. **No fabricated facts reach a user.** Not "the model is prompted not to" — mechanically checked.
2. **A tenant cannot read or write another tenant's data**, including when a handler forgets to filter.
3. **Spend is attributable** per tenant, per purpose, per conversation.
4. **Model choice is a config change**, so a brokerage can run self-hosted.
5. **Quality is measurable** rather than asserted.

### Non-goals

Negotiation, legal advice, anything that commits the agency, and real-time voice.
The first three are refused by design and routed to a human; the last needs media
streaming and barge-in, which is a different system.

---

## 2. Stack

| Concern | Choice |
|---|---|
| Language | Python 3.11+ |
| HTTP | FastAPI + uvicorn |
| ORM | SQLAlchemy 2.0 (async, `asyncpg`) |
| Validation | Pydantic v2 / pydantic-settings |
| Database | PostgreSQL + pgvector; SQLite (`aiosqlite`) for tests |
| Migrations | Alembic (sync `psycopg` driver) |
| Queue | arq over Redis |
| Cache / limiter | Redis |
| Models | Anthropic Messages API; any OpenAI-compatible server (vLLM, Ollama, TGI, llama.cpp) |
| OCR | pypdfium2 + pytesseract + Pillow |
| Auth | PyJWT, argon2-cffi |
| Logs / metrics | structlog, prometheus-client |
| Quality gates | ruff, mypy, pytest |

---

## 3. Request lifecycle

```mermaid
flowchart TD
    A[HTTP request] --> B[AccessLogMiddleware]
    B --> C[RequestContextMiddleware<br/>binds request id]
    C --> D[Auth dependency<br/>JWT or API key → Principal]
    D --> E[Tenant bound into contextvars]
    E --> F[Router app/api/v1/]
    F --> G{Needs a model?}
    G -- no --> H[Service layer] --> I[(Postgres)]
    G -- yes --> J[build_* agent] --> K[AgentRunner loop]
    K --> L[Tools] --> H
    K --> M[LLMGateway] --> N[Provider]
    M --> O[(llm_calls telemetry)]
    K --> P[Grounding check]
    P --> Q[Persist turn, commit, respond]
```

Middleware order is deliberate: `AccessLogMiddleware` is added first and therefore
sits outermost, so a request id exists before anything logs.

---

## 4. Components

### 4.1 Entry — `app/main.py`

`create_app()` assembles the application: middleware, exception handlers, nine v1
routers, and the static web UI mounted last so it cannot shadow an API route.
Lifespan closes model providers, Redis and the DB engine.

Schema changes are **never** applied on startup — only by Alembic — because two
instances booting at once would race to create the same tables.

### 4.2 Core — `app/core/`

| Module | Responsibility |
|---|---|
| `config.py` | one `Settings` object, read once at import, `@lru_cache`'d |
| `context.py` | request-scoped contextvars: request id, org, user |
| `errors.py` | the error taxonomy; each carries a stable `code` and `status_code` |
| `logging.py` | structlog — JSON when deployed, human-readable locally |
| `security.py` | argon2 password hashing, API key generation, JWT issue/verify |

`context.py` is the spine of tenancy. Identity is carried in contextvars rather than
threaded through every signature, because the ORM layer reads `current_org_id()`
directly — see §5.1.

### 4.3 Persistence — `app/db/` and `app/models/`

`db/base.py` holds the declarative base and three mixins: `UUIDPrimaryKeyMixin`
(UUIDv4 — sequential integers leak volume and let one tenant guess another's row
ids), `TimestampMixin`, and `TenantScoped`.

`db/types.py` provides portable column types (`JSONColumn`, `UTCDateTime`,
`StringEnum`, `EmbeddingColumn`) so production can run PostgreSQL while the test
suite runs SQLite with no services.

Tables:

| Model | Notes |
|---|---|
| `Organization`, `User`, `ApiKey`, audit trail | tenancy and identity |
| `Property`, `PropertyMedia` | the catalogue; `search_document` + `embedding` columns |
| `Lead`, `LeadActivity` | requirement accumulated turn by turn, so every field is optional |
| `Conversation`, `Message` | one thread per buyer across every channel |
| `Appointment` + availability rules | site visits |
| `Document`, `DocumentExtraction` | artefact vs. one attempt at structuring it |
| `Task`, `OutboundMessage` | intent vs. record of an actual send |
| `LLMCall` | one row per model call |

Two splits are deliberate. `Document` / `DocumentExtraction` means re-running a newer
prompt **adds a row** instead of overwriting the old answer, which is what makes
extraction accuracy measurable over time. `Task` / `OutboundMessage` separates
"call this lead on Thursday" from "a message was actually sent", giving delivery
receipts and suppression somewhere to live.

### 4.4 Model access — `app/llm/`

Every model call in the application goes through `LLMGateway.complete()`. Nothing
else talks to a provider.

- `types.py` — provider-neutral `Message`, `ToolCall`, `ToolResult`, `Usage`, `Completion`.
- `base.py` — the provider interface.
- `anthropic_provider.py`, `openai_compat_provider.py` — the two implementations.
- `pricing.py` — USD per million tokens, keyed by model-family substring.
- `gateway.py` — fallback, telemetry, one error contract.

**Fallback policy.** On `LLMError` (transport or availability) the gateway retries
against the fallback provider — usually a smaller self-hosted model, because a
weaker answer beats a 503. On `LLMContentError` it does **not**: the request itself
was wrong, and sending it to a second provider only wastes another call. Per-provider
retries (`llm_max_retries`, default 2) happen below the gateway.

**Telemetry.** `_attempt` emits a `CallRecord` on both the success and failure paths.
A timeout after 4k input tokens still cost those tokens.

### 4.5 Agents — `app/agents/`

An agent is a *configuration* of one shared loop, not a class hierarchy.

```
agent = system prompt + ToolRegistry + knobs (temperature, max_tokens, max_iterations, model)
```

`runtime.py::AgentRunner.run()` is the loop: call the model with the registry's tool
specs; if it asked for tools, execute them **sequentially** (they share one DB session
and a later call usually depends on an earlier one), append the results, repeat up to
`max_iterations` (8). At the cap it makes one final no-tools call so the user always
gets a reply. It returns an `AgentTurn` carrying content, citations, every tool
invocation, usage, iterations and `hit_iteration_cap`.

The runner does **no** grounding, persistence or retrying. Those wrap it, which is
why the same loop serves every agent and why a turn can be re-run on the same input.

| Agent | Module | Tools | Writes? | Failure behaviour |
|---|---|---|---|---|
| Buyer assistant | `buyer_assistant.py` | 5 read | no | retry once, then refuse in words |
| Lead qualifier | `lead_qualifier.py` | 3 read + 5 write | leads, visits | same, plus tool-level refusals |
| Owner intake | `listing_intake.py` | 2 write + guidance + handoff | drafts only | same, owner-specific wording |
| Follow-up drafter | `follow_up.py` | 2 read | no | empty draft — a human writes it |
| Listing enrichment | `listing_enrichment.py` | none (single call) | description | discard the draft, keep old copy |
| Document extractor | `document_extractor.py` | none (two calls) | extraction rows | flag for human review |

Note the last two are not tool loops. **If the output is structured data or prose
about facts you already hold, don't use a loop** — there is nothing to look up.

`prompts.py` holds every system prompt in one module, so agent behaviour can be
reviewed together and a prompt change reads as a diff.

### 4.6 Tools — `app/agents/tools/`

A tool is a Pydantic argument model plus an async handler. The JSON schema shown to
the model is *derived* from that model (`Tool.spec()`, with `$ref`s inlined because
several providers reject them), so the advertised contract and the enforced one
cannot drift.

`Tool.invoke()` validates, then runs. Both failures come back as **tool results, not
exceptions**: a validation error is fed to the model, which usually corrects its own
call, and a crash becomes "the X tool failed" rather than ending the conversation.
An unknown tool name returns the list of real ones — smaller models invent names and
usually recover when told.

`ToolContext` carries `db`, `org_id`, `lead_id`, `conversation_id`, `user_id`,
`channel`. Passed explicitly so a tool is unit-testable and the tenant is visible at
the call site. `ToolOutcome` carries `content` (what the model reads), `data` (what
the API returns, so the UI renders real records instead of re-parsing prose) and
`citations` (provenance).

`mutates_state = True` marks writers; `ToolRegistry.read_only()` strips them.

### 4.7 Services — `app/services/`

Business logic. Tools and routers are thin adapters over this layer.

| Module | Strategy |
|---|---|
| `property_service` | hybrid search; draft creation; comparable price distributions |
| `lead_service` | transparent rule-based scoring; requirement accumulation; round-robin assignment |
| `scheduling_service` | availability **derived**, never stored |
| `conversation_service` | one thread per buyer across channels; turn persistence; citation tracking |
| `document_service` | content-addressed storage; the OCR→extract pipeline |
| `ocr` | per-page strategy by content, not by file extension |
| `document_schemas` | one Pydantic schema per document kind; every field optional |
| `red_flags` | deterministic checks over extracted fields |
| `finance` | closed-form EMI and affordability maths |
| `telemetry_service` | spend recording and dashboard aggregations |

### 4.8 Channels — `app/channels/`

`base.py` defines `InboundMessage`; everything above the adapters works with it, so
adding a provider is a new file rather than a change to the qualifier, the worker or
the webhook route. Two things are non-negotiable for any adapter: **signature
verification** (a webhook is a public endpoint) and **a provider message id**
(providers retry, so there must be something to deduplicate on).

`registry.py` reads per-tenant credentials from `Organization.settings['channels']`,
not environment variables, because each brokerage brings its own WhatsApp number and
Twilio account — a platform-wide env var cannot express that.

Voice is handled as a **post-call transcript**: a transcription is fed to the
qualifier exactly like a message.

### 4.9 Background work — `app/workers/queue.py`

arq worker: `max_jobs=4`, `job_timeout=900`, `max_tries=3`.

| Job | Trigger |
|---|---|
| `process_document_job` | enqueued on upload |
| `reply_to_inbound_job` | enqueued by the webhook |
| `send_visit_reminders` | hourly, :05 |
| `expire_overdue_visits` | hourly, :20 |
| `retry_failed_documents` | hourly, :35 |
| `queue_stale_lead_followups` | daily, 04:00 |
| `mark_task_done` | ad hoc |

Every job re-establishes its tenant with `acting_as()` before touching the database.
The worker has no ambient tenant, so a job that forgot reads **nothing** rather than
everything.

### 4.10 Evaluation — `app/evals/`

A 50-document labelled corpus with a manifest, scored on four axes that regress
independently: field accuracy, **fabrication rate** (weighted separately — a missing
field is a nuisance, an invented one is a liability), red-flag recall plus false
alarms, and cost/latency per document. Runs against whichever provider is configured,
so a hosted model and a self-hosted one are compared by the same harness.

`scoring.py` exists because field equality is not string equality: `"Rs. 50,00,000"`
and `5000000.0` are the same answer. It is deliberately **not** generous in the other
direction — a value extracted where the label says the document was silent counts as
a fabrication, not a miss.

---

## 5. Strategies

### 5.1 Tenancy: three layers, because one was not enough

**Layer 1 — the ORM session.** Two SQLAlchemy event listeners in `db/base.py`:

- `do_orm_execute` adds `WHERE org_id = <current tenant>` to every ORM SELECT via
  `with_loader_criteria`. **With no tenant bound the criteria compares against NULL**,
  which matches nothing because `org_id` is `NOT NULL`. Forgetting to bind a tenant
  returns nothing rather than everything.
- `before_flush` stamps `org_id` on new rows and raises `ForbiddenError` on any
  insert, update or delete that crosses tenants.

**Layer 2 — PostgreSQL row-level security.** Policies on every tenant table, keyed on
an `app.current_org_id` setting bound per session by `_bind_tenant_guc()`
(`db/session.py`), which uses `set_config` rather than `SET LOCAL` because it accepts a
bound parameter. This covers hand-written SQL and reporting jobs that never go through
the ORM. Two real holes were found while verifying it, and both are why
`scripts/verify_rls.py` exists:

- A PostgreSQL **superuser bypasses RLS entirely** — the policies existed, the
  migration was green, and every tenant could still read every row. The application
  now connects as a non-superuser `estate_app` role created by
  `scripts/db/01_app_role.sql`, while migrations run as the owner.
- `organizations` has no `org_id` — it *is* the tenant — so it was left unpoliced and
  every tenant could read the full customer list. It now has a policy keyed on its own
  primary key.

**Layer 3 — HTTP.** Tests assert another tenant's listing is a 404 even when you know
its UUID (`tests/test_tenant_isolation.py`).

Crossing tenants deliberately goes through one named helper, `platform_session()`,
which lifts **both** guards together — the ORM filter via `context.unscoped()` and the
database policies via `app.bypass_rls`. Lifting only one returns nothing and looks
convincingly like "no work to do", which is why it is a single helper rather than two
flags. Note it sets `bypass_rls` session-level rather than transaction-local, because
the worker commits between units of work and must stay unscoped across them.

### 5.2 Grounding: prompts are not an enforcement mechanism

A 7B model asked for stock in a city the agency does not cover will invent plausible
apartments **with reference codes**, having called no tool. So `grounding.py` checks
mechanically, after the fact:

1. Reference codes in the answer (`\b[A-Z]{2,5}-[A-Z0-9]{1,8}\b`) must appear in the
   turn's tool citations, or have been cited earlier in the same conversation.
2. An answer that describes stock at all must have called a retrieval tool.
3. A bare price is rejected unless something retrieved or computed it.

A failure is retried once with the specific complaint named, then the answer is
replaced outright. No second model is asked to judge the first — the check is
textual, deterministic and free.

**The same guard fails differently per agent**, because the reader differs: the buyer
assistant refuses in words, the drafter returns an empty draft, enrichment discards
the copy and keeps what was there.

### 5.3 Tools as the permission model

A prompt is a request; a tool list is a boundary. The buyer assistant has no write
tools, so no instruction in a buyer's message can make it book anything. The intake
agent can only create `DRAFT` rows and is refused outright on a live listing — both
enforced in the tool, not asked for in the prompt.

### 5.4 Consent before computation

No automated follow-up goes to a lead who has not opted in (Indian outreach rules).
`consent_to_contact` is never inferred from someone continuing to talk, and the
drafter checks `lead.is_contactable` **before** the model is called, so a message
that cannot be sent costs nothing.

### 5.5 Drafts are quarantined

`LISTABLE_STATUSES` excludes `DRAFT`, at the service layer rather than per call site,
so nothing an intake agent records can reach a buyer until a human moves it on.

### 5.6 Availability is derived, never stored

Free slots are computed as recurring working hours minus booked visits. A slot table
would have to be rewritten on every booking, and a crash between the two writes
leaves a slot double-booked or lost. All reasoning happens in the organisation's
local timezone — "Tuesday afternoon" is a local idea — and everything persists in UTC.

### 5.7 Rules where there is a right answer

Lead scoring is a transparent weight table (timeline 30, budget 20, location 15,
contactable 15, configuration 10, financing 5, purpose 5; hot ≥70, warm ≥40) with a
per-signal breakdown. A broker must be able to ask "why is this lead 80" and argue
with the weights — impossible if the number came out of a prompt. The model finds the
facts; weighting them is a business decision that belongs in code.

Same reasoning for `finance.py` (EMI is arithmetic, not generation) and
`red_flags.py` (a rule comparing two numbers will not occasionally decide they match).

### 5.8 Hybrid search

Structured constraints in SQL because they are hard requirements the buyer stated;
ranking within those results is semantic when an embedding is available and the buyer
described what they want in prose, otherwise cheapest-first, which is what buyers
expect. The embedding is computed from `search_document` and invalidated whenever
that text changes.

### 5.9 OCR by content, not by extension

Three shapes arrive: PDFs with a real text layer, PDFs that are photographs of a
registered deed, and phone photos. Running OCR on a real text layer is slower *and*
less accurate than reading the text already there, so each page is handled by what it
actually contains.

### 5.10 Content-addressed uploads

Documents are keyed by SHA-256. Brokerages email the same deed around repeatedly;
extracting it twice costs money and produces two answers someone must reconcile.

### 5.11 Cost attribution

Every call carries an `LLMPurpose`, which is the grouping key of the dashboard.
Telemetry is written **on its own session**: if the request rolls back, the tokens
were still spent, and losing that row is how cost reporting drifts from the invoice.
An unknown Anthropic model prices as mid-tier, never zero, so a typo inflates the
report rather than hiding spend. Grounding retries add both attempts' usage.

Containment knobs: 8 tool iterations, per-agent `max_tokens` (400–1200), 16 replayed
history turns, 60k-char document window (65% head / 35% tail — the parties and the
registration endorsement live at the two ends), and per-org rate limits.

### 5.12 Fail open vs. fail closed

Chosen per component, never by habit:

| Component | Behaviour on its own failure | Why |
|---|---|---|
| Tenant scoping | **closed** (returns nothing) | a leak is unrecoverable |
| Rate limiter | **open** (allows traffic) | a Redis blip would otherwise be a full outage |
| Liveness probe | no dependency checks | otherwise a DB blip restarts healthy pods into a crash loop |
| Readiness probe | checks dependencies | that is what it is for |
| Red-flag model pass | survivable — rules still run | the extraction is the primary output |
| Embedding unavailable | degrade to cheapest-first | results are still correct, just ranked differently |

### 5.13 Webhooks: the most exposed surface

The only unauthenticated routes. Three rules: the **tenant comes from the URL path**,
never the payload; the signature is verified against that tenant's secret using the
**raw bytes** before the body is parsed (re-serialising JSON changes the digest); and
the handler returns 200 as soon as the message is stored, leaving the reply to the
worker, because providers time out in seconds and would otherwise retry — answering
the buyer twice.

### 5.14 Provider neutrality

Provider-specific shapes stop at `app/llm/`. Above it everything speaks
`CompletionRequest` / `Completion`, so running Qwen behind vLLM instead of Claude is
configuration. The OpenAI-compatible adapter targets the wire protocol rather than a
runtime, which is what lets production use vLLM and a laptop use Ollama.

### 5.15 Versioned extractions

Re-extraction inserts rather than updates. Accuracy over time is a query, not an
archaeology project.

---

## 6. API surface

| Prefix | Endpoints |
|---|---|
| `/v1/auth` | login, refresh, me, password, users (list/create/deactivate), api-keys (list/create/revoke) |
| `/v1/properties` | search, fetch, create, update, withdraw, **enrich**, embeddings/refresh |
| `/v1/leads` | list, create, fetch with history, update, rescore, pipeline/summary |
| `/v1/chat` | buyer assistant, `/qualify`, `/intake` |
| `/v1/appointments` | availability, list, book, fetch, reschedule, cancel, outcome, availability rules, calendar load |
| `/v1/documents` | upload, list, fetch, process, extractions, review, delete |
| `/v1/dashboard` | cost, cost per conversation, quality, documents, overview |
| `/v1/webhooks` | `GET|POST /{provider}/{org_slug}` — verification + inbound |
| `/health` | `live`, `ready`, `/metrics` |

**Authentication.** Staff present a bearer JWT (30-minute access, 14-day refresh,
HS256); server-to-server callers and the chat widget present an API key, which
identifies an organisation but no user. Both resolve to a `Principal` and bind the
tenant before any query runs. Roles: `AGENT` < `MANAGER` < `ADMIN`, enforced with
`RequireAgent` / `RequireManager` / `RequireAdmin`; API keys additionally carry
scopes (`chat:write`, `properties:read`, …). Owner contact details are gated behind
`include_private`, which the buyer-facing path never sets.

---

## 7. Testing and quality gates

- **133+ tests**, SQLite-backed, no running services required.
- The model is replaced by a `ScriptedProvider` returning a fixed sequence, so tests
  assert *orchestration* — tool wiring, persistence, grounding enforcement, tenant
  isolation. Model prose quality is a different question, answered by the evals.
- `ruff format --check`, `ruff check`, and **mypy as a blocking CI gate**.
- Tenant isolation has its own test module, as does grounding.

---

## 8. Deployment

`docker-compose.yml` runs four services — `db` (Postgres), `redis`, `api`, `worker` —
with `pgdata` and `redisdata` volumes. The API and worker share an image and differ
only in command. Migrations run as a separate step, never on boot, **as the owner
role**; the application itself connects as the least-privilege `estate_app` role so
row-level security applies to it. That distinction is load-bearing — see §5.1.

Observability: structured JSON logs carrying request id and tenant, Prometheus metrics
at `/metrics`, and the cost/quality dashboard endpoints.

---

## 9. Known gaps

Honest list, roughly by value:

1. **Prompt caching is measured but never requested.** `cached_tokens` is read back
   and priced at a tenth of normal input, but nothing sets `cache_control`. Every turn
   re-sends a long static system prompt at full price, on every tool iteration.
2. **No budget enforcement.** Spend is visible; nothing caps it. The partial index
   `ix_llm_calls_failures` exists "for the alerting query" and there is no alerting.
3. **History is trimmed by turn count, not tokens.** 16 long turns is a very different
   prompt from 16 short ones.
4. **Nothing is cached.** Redis does rate limiting and the job queue only. Listing
   search deliberately must not be cached, but dashboard rollups and comparable-price
   aggregates could be.
5. **No live voice.** Transcripts only.
6. **`AgentRunner`'s per-agent `model` override is unused** — cheap agents such as the
   drafter could run on a smaller model today.
7. **Four agents duplicate the retry-once-then-refuse wrapper.** It differs only in
   the refusal behaviour; it could be one function taking a failure policy.
