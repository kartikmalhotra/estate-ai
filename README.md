# Estate AI

[![CI](https://github.com/kartikmalhotra/estate-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/kartikmalhotra/estate-ai/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)

A multi-tenant platform that gives a real estate brokerage four things: a
buyer-facing assistant that can only describe listings that exist, document
intelligence that reads sale deeds and RERA certificates into structured data
with page-level evidence, a lead qualifier that books site visits against real
agent calendars, and measurement of all of it.

It runs on Claude or on a self-hosted model behind vLLM/Ollama. That is a
configuration change, not a code change.

For the full system design — every component, every strategy, and the reasoning
behind each — see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

```
                          ┌─────────────────────────────┐
  buyer (web / WhatsApp)  │  buyer assistant            │
  ──────────────────────► │  grounding guard enforced   │──┐
                          └─────────────────────────────┘  │
                          ┌─────────────────────────────┐  │   ┌──────────────┐
  enquiry (voice / chat)  │  lead qualifier + booker    │──┼──►│  PostgreSQL  │
  ──────────────────────► │  scores, records, books     │  │   │  + pgvector  │
                          └─────────────────────────────┘  │   │  RLS per     │
                          ┌─────────────────────────────┐  │   │  tenant      │
  documents (PDF / scan)  │  OCR → extract → red flags  │──┘   └──────────────┘
  ──────────────────────► │  evidence + confidence      │
                          └─────────────────────────────┘
                                        │
                          ┌─────────────────────────────┐
                          │  evals + cost dashboard     │
                          └─────────────────────────────┘
```

---

## What is actually built

| Capability | State |
|---|---|
| Multi-tenant isolation, ORM-enforced **and** PostgreSQL RLS | Verified by 12 ORM tests, 18 HTTP tests and `scripts/verify_rls.py` |
| Document AI: OCR → fields → red flags, with page-level evidence | 97% field accuracy on a six-document pilot; full 50-doc run outstanding |
| Buyer assistant with mechanical grounding enforcement | Catches and refuses fabricated listings |
| Lead qualification, scoring and site-visit booking | Conflict-free against real agent calendars |
| Evals: accuracy, fabrication, red-flag recall, cost, latency | 50-document labelled corpus, gated in CI |
| Cost dashboard per tenant, purpose and model | One row per model call |
| WhatsApp / SMS / voice transcripts | Signed webhooks per tenant, deduplicated, replies sent by the worker |
| REST API | 48 operations, two credential types |
| Background worker | Document processing, reminders, re-engagement |

118 tests, no external services required to run them. mypy is clean and enforced.

---

## Running it

### Prerequisites

- Python 3.11+
- Docker (or Colima / Podman) for PostgreSQL and Redis
- `tesseract` for OCR of scanned documents — `brew install tesseract`, or
  `apt-get install tesseract-ocr tesseract-ocr-eng`
- A model: either an `ANTHROPIC_API_KEY`, or a local Ollama / vLLM server

### Setup

```sh
cp .env.example .env            # then edit SECRET_KEY and your model settings
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -e ".[dev]"

docker-compose up -d db redis   # PostgreSQL 16 + pgvector on 55432, Redis on 56379
```

Migrations run as the **owner** role; the application connects as the
least-privilege `estate_app` role so that row-level security applies to it.
That distinction is load-bearing — see [Tenant isolation](#tenant-isolation).

```sh
# Migrate as the owner.
DATABASE_URL=postgresql+asyncpg://estate:estate@127.0.0.1:55432/estate \
  .venv/bin/alembic upgrade head

# Seed a demo tenant, then embed its listings for semantic search.
DATABASE_URL=postgresql+asyncpg://estate:estate@127.0.0.1:55432/estate \
  .venv/bin/python scripts/seed.py
.venv/bin/python scripts/embed_listings.py

# Serve.
.venv/bin/uvicorn app.main:app --reload
```

API docs at `http://127.0.0.1:8000/docs`, the buyer interface at `/`.

The seed script prints demo credentials and a widget API key. Sign in with the
`org_slug` plus email and password:

```sh
curl -s localhost:8000/v1/auth/login -H 'content-type: application/json' \
  -d '{"org_slug":"acme-realty","email":"owner@acme-realty.in","password":"Estate-Demo-2026!"}'
```

### Background worker

Document processing is too slow to hold a request open — OCR plus two model
passes over a forty-page deed is minutes.

```sh
.venv/bin/arq app.workers.queue.WorkerSettings
```

It also runs the scheduled work: visit reminders, closing out overdue visits,
and re-engaging leads that have gone quiet.

### Everything at once

```sh
docker-compose up --build
```

---

## Choosing a model

One setting switches the whole system.

```sh
# Claude
LLM_PROVIDER=anthropic
ANTHROPIC_API_KEY=sk-ant-...
ANTHROPIC_MODEL=claude-sonnet-5-5

# Self-hosted: vLLM, Ollama, TGI, llama.cpp — anything speaking the
# OpenAI chat-completions protocol.
LLM_PROVIDER=openai_compat
OPENAI_COMPAT_BASE_URL=http://127.0.0.1:8001/v1
OPENAI_COMPAT_MODEL=meta-llama/Llama-3.1-8B-Instruct
```

Serving Llama with vLLM, with tool calling enabled:

```sh
vllm serve meta-llama/Llama-3.1-8B-Instruct \
  --enable-auto-tool-choice --tool-call-parser llama3_json --port 8001
```

`LLM_FALLBACK_PROVIDER` names a second backend used when the primary is
*unavailable*. It is not used when the primary rejects a request as malformed,
because the same request would be rejected twice and the second call is wasted.

Embeddings are served separately (`EMBEDDING_PROVIDER`), since Anthropic does
not provide an embedding model. Semantic listing search needs PostgreSQL with
pgvector; without it, search degrades to structured filters ordered by price
rather than failing.

---

## Tenant isolation

Multi-tenancy is enforced at three layers, because one of them was not enough.

**1. The ORM session.** Every ORM `SELECT` has `WHERE org_id = <current
tenant>` injected by a SQLAlchemy event, and inserts are stamped with the
acting tenant. It fails *closed*: with no tenant bound, the criterion compares
against `NULL`, which matches nothing. A handler that forgets to filter returns
an empty list, not somebody else's data.

**2. PostgreSQL row-level security.** Policies on every tenant table, keyed on
a `app.current_org_id` setting bound per connection. This covers hand-written
SQL and future reporting jobs that never go through the ORM.

**3. The HTTP layer.** Tests assert that another tenant's listing is a 404 even
when you know its UUID.

Two real holes were found while verifying layer 2, and both are the reason
`scripts/verify_rls.py` exists:

- A PostgreSQL **superuser bypasses RLS entirely**. The policies existed, the
  migration was green, and every tenant could still read every row. The
  application now connects as a non-superuser `estate_app` role, created by
  `scripts/db/01_app_role.sql`.
- `organizations` has no `org_id` — it *is* the tenant — so it was left
  unpoliced, and every tenant could read the full customer list. It now has a
  policy keyed on its own primary key.

Crossing tenants deliberately — the worker scanning due work across the
platform — goes through `platform_session()`, which lifts the ORM filter and
the database policy together. Lifting only one returns nothing and looks
convincingly like "no work to do", which is why it is a single named helper
rather than two flags.

---

## Grounding: why prompts are not an enforcement mechanism

The buyer assistant's prompt forbids describing a property that no tool
returned. Running it against the seeded catalogue, `qwen2.5:7b` was asked for
stock in a city the agency does not cover and replied:

> I searched for properties in Mumbai under ₹50 lakh and found a few options.
> **PNQ-003:** Modern 2 BHK in Andheri, ₹48 lakh, 950 sqft …

It called **no tool at all**. The listings, the prices and the localities were
invented, and the reference codes belonged to real but entirely different
properties. A buyer could act on that.

So grounding is now checked mechanically after the fact, in
`app/agents/grounding.py`:

- Every listing reference in an answer must have come from a tool result in
  this turn, or have been cited earlier in the same conversation.
- An answer that describes stock while having retrieved none is rejected on
  its shape.
- Monetary figures are grounded by the calculation tools, so an EMI answer
  quoting "₹76 lakh" is not mistaken for an invented listing price.

A failure triggers one corrective retry naming the specific problem — which
usually works, because the model simply skipped the search. If the retry is
still ungrounded, the answer is replaced with a refusal that offers a human
advisor. Showing a buyer invented listings is worse than admitting we cannot
help.

Loan figures are never generated. `calculate_emi` and `estimate_budget` are
closed-form formulas the model calls as tools; its job is to choose the tool
and explain the result.

---

## Document intelligence

Upload a sale deed, lease agreement or RERA certificate and get structured
fields, each with the page and the verbatim quote it came from, plus red flags
a buyer's advocate would raise.

```sh
curl -s localhost:8000/v1/documents \
  -H "Authorization: Bearer $TOKEN" \
  -F file=@sale-deed.pdf -F kind=sale_deed -F process_now=true
```

**OCR picks its method per page.** A PDF exported from a word processor has a
real text layer; OCRing it anyway would be slower *and* less accurate. A
scanned page is rendered at configurable DPI and passed to tesseract. Page
granularity is what lets an extracted field cite where it came from.

**Rules do the arithmetic, not the model.** Anything with a right answer is
checked in `app/services/red_flags.py`: the amount in words against the figure
(with a parser for Indian numbering, so "One Crore Twenty Five Lakh" is
12,500,000 and not 10,000,025), registration date against execution date,
carpet area against built-up area, RERA number format per state authority,
whether the same party appears on both sides. The model contributes flags too,
but a rule comparing two numbers does not occasionally decide they match.

**Confidence gates human review.** A field the model could not evidence with a
quote is penalised rather than trusted. A sale deed with no consideration
amount goes to review whatever its average confidence looks like.

**Corrections become labels.** A reviewer's fixes are stored alongside the
model's answer rather than overwriting it, so the original stays measurable and
each correction is a labelled example the eval set can grow by.

---

## Evals

Extraction accuracy cannot be claimed without ground truth, and real deeds
cannot be committed to a repository — they are private documents naming real
people. So the corpus is synthesised from known field values, which become the
labels.

```sh
python scripts/generate_eval_corpus.py --count 50
python scripts/run_evals.py extraction --concurrency 4
```

Three things vary deliberately, because they are what breaks extraction in
practice: **rendering** (some documents keep a text layer, others are
rasterised to noisy, slightly rotated images so the real OCR path is
exercised), **phrasing** (clause wording, date formats, party counts), and
**planted defects** with the red-flag code each should produce.

Four metrics, because each regresses independently:

- **Field accuracy** — of the fields a document states, how many were extracted
  correctly.
- **Fabrication rate** — how often a value was produced for something the
  document never said. Weighted separately from a miss: a missing field is a
  nuisance, an invented one is a liability.
- **Red-flag recall and false alarms** — caught defects, and clean documents
  wrongly alarmed.
- **Cost and latency** — per document, so a quality gain can be weighed against
  what it costs to serve.

Gates live in `app/evals/thresholds.json`. Quality gates apply to every
provider; latency and cost are overridden per provider, because a self-hosted
7B model on a laptop and a hosted model are minutes apart on latency while
being held to the same accuracy.

### What the first run found

A six-document pilot run (`--limit 6`, against a self-hosted `qwen2.5:7b`)
reported 76% accuracy and a 15.7% fabrication rate. Three of the four causes
were bugs in the harness, not the model:

| Finding | Cause |
|---|---|
| "Fabricated" `property_address`, `witness_names` | The generator wrote them into the document but not into the labels, so correct extractions scored as inventions |
| `encumbrances_mentioned` scored as missed | The label asserted `False` where the document was *silent*; `null` was the correct answer |
| `long_lease_unregistered` false alarm | The generator emitted 24-month unregistered leases as "clean" — the rule was right and the corpus was wrong |
| Reversed lease dates never flagged | **Real.** The model silently repaired a document that ran from 2028 to 2026, hiding the defect. The prompt now forbids correcting contradictions |

After fixing the first three, the same six-document pilot reported **97.1%
field accuracy, 0.85% fabrication and 0% false alarms**. That is a pilot
figure on n=6, not a headline result: the full fifty-document run against a
hosted model has not been completed, and the number here will be replaced with
it rather than extrapolated from six. A scoring tolerance bug was also caught here — a 0.5% relative
band on a ₹5 crore consideration waves through ₹2.5 lakh of error, so numeric
comparison is now an absolute epsilon that only absorbs representation
differences.

CI runs the evals nightly and on any change to the prompts, schemas, rules or
OCR, and writes the metrics table into the run summary.

---

## Channels: WhatsApp, SMS and voice

A brokerage points its WhatsApp Business or Twilio webhook at a URL carrying
its own slug, and configures its credentials under `settings.channels`:

```
POST /v1/webhooks/whatsapp_cloud/{org_slug}
POST /v1/webhooks/twilio/{org_slug}
```

These are the only unauthenticated routes in the service, so three rules hold:

- **The tenant comes from the path, never the payload.** A body field naming
  an organisation would let anyone address any tenant.
- **The signature is verified against that tenant's own secret, over the raw
  bytes.** Re-serialising parsed JSON changes the digest, so the route hands
  the adapter exactly what arrived. A wrong signature is a 403; an unknown
  tenant or unconfigured channel is a flat 404 that reveals nothing.
- **The handler returns as soon as the message is stored.** Providers time out
  in seconds and an agent loop takes longer, so a slow 200 means a retry and
  a buyer answered twice. The reply is generated by the worker.

Inbound messages are deduplicated on the provider's own message id, because
providers retry. Replies are suppressed unless the lead has consented to
contact: an inbound message is a strong signal, but it is not an opt-in, and
the qualifier records consent explicitly when it is given.

Voice is handled as a post-call transcript rather than a live conversation —
a Twilio transcription callback becomes a turn like any other.

## Cost and quality dashboard

One row per model call, attributed to a tenant and a purpose.

```
GET /v1/dashboard/cost      spend by purpose / model / provider, daily trend,
                            p50 / p95 / p99 latency, recent failures
GET /v1/dashboard/quality   tool-use and citation rates, handoff rate
GET /v1/dashboard/documents throughput, review load, OCR confidence
GET /v1/dashboard/overview  listings, pipeline, visits, spend
```

Telemetry is written on its own session, not the request's: if a request fails
and rolls back, the tokens were still spent and the bill will still arrive.
Self-hosted models are costed at zero — their cost is the GPU, which does not
vary per token — while tokens and latency are still recorded so a self-hosted
deployment can be compared against the API on throughput.

---

## Testing

```sh
pytest                      # 118 tests, no services needed
pytest --cov=app
mypy app                    # enforced in CI, zero errors
python scripts/verify_rls.py   # needs PostgreSQL
```

The suite runs on SQLite so it needs nothing running, which is why portable
column types exist (`app/db/types.py`). One bug that found: SQLite returns
naive datetimes where PostgreSQL returns aware ones, which crashed the
appointment overlap check with `can't compare offset-naive and offset-aware
datetimes`. `UTCDateTime` now normalises on the way out so no caller has to
know which backend it is talking to.

Chat tests drive the endpoints with a scripted model, so they assert
orchestration — tool wiring, persistence, grounding, booking — rather than any
model's prose. Prose quality is the eval harness's job; they are different
questions and conflating them gives you a flaky test suite that measures
nothing.

---

## Layout

```
app/
  core/        settings, context (tenancy), errors, logging, security
  db/          engine, session, declarative base, tenant enforcement, types
  models/      17 tables
  schemas/     request and response models
  llm/         provider-neutral types, Anthropic, OpenAI-compatible, gateway
  agents/      tool-calling runtime, tool registry, prompts, grounding,
               buyer assistant, lead qualifier, document extractor
  services/    property search, finance, leads, scheduling, documents, OCR,
               red-flag rules, conversations, telemetry
  api/         middleware, errors, dependencies, rate limiting, v1 routers
  workers/     arq jobs and schedules
  evals/       scoring, extraction eval, thresholds, generated corpus
  web/         buyer interface
migrations/    Alembic
scripts/       seed, embed, corpus generation, eval runner, RLS verification
```

---

## Deliberate choices

**Tenancy in the session, not in handlers.** A guard you have to remember is a
guard you will forget. The ORM filter and the RLS policy both fail closed.

**Rules where there is a right answer.** Amount-in-words against figures, date
ordering, area consistency, EMI. These are not judgement calls, and a model
that is right 97% of the time is wrong 3% of the time about a sale
consideration.

**Grounding enforced, not requested.** Demonstrated above.

**Scoring a broker can argue with.** Lead scores come from weights in
`app/services/lead_service.py`, with a per-signal breakdown stored on the row.
A score from a prompt cannot be explained, defended or tuned.

**Availability derived, not stored.** Free slots are working hours minus booked
visits. A slot table would need rewriting on every booking, and a crash between
the two writes leaves a slot either double-booked or lost.

**Listings are withdrawn; documents are deleted.** Deals reference listings, so
deleting one orphans the history of every transaction that touched it. A
document is personal data a client may ask to have removed, so that genuinely
removes it.

**Extractions accumulate.** Re-running adds a row rather than overwriting, which
is what makes a prompt or model change measurable.

---

## Known limitations

- **The corpus is synthetic.** It varies rendering, phrasing and defects, but
  it is not a substitute for real registered deeds with real registry
  scan quality. Before a pilot, the eval set should be extended with real
  documents — which the review flow already produces, since each correction is
  a labelled example.
- **Voice is post-call, not live.** A Twilio transcription callback is fed to
  the qualifier like any other message, so a buyer who leaves a voicemail gets
  qualified and followed up. Real-time call handling — media streaming,
  barge-in, interruption — is a different system and is not built.
- **The channel adapters are unverified against live providers.** Signature
  schemes, payload shapes and send calls are implemented from Meta's and
  Twilio's documented formats and covered by tests, but no message has gone
  through a real WhatsApp Business account.
- **RERA numbers are format-checked, not verified.** Confirming a registration
  is live means querying the state authority's portal.
- **Red-flag severities are not legal advice.** They are the questions a
  buyer's advocate would ask, surfaced early.
