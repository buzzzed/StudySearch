# StudySearch

Upload your class material, ask questions about it, and check every answer against the exact passage it came from. Then practise with flashcards and quizzes built from the same notes, and come back to your history later.

The core promise: **an answer is only as good as its source.** Each answer links to the passage (file, slide/page, exact text) it relied on, and when your notes don't contain the answer the app says so instead of guessing.

## Features

- **Upload** PPTX (slide by slide), PDF (page by page), DOCX, TXT and Markdown, up to 50 MB each. A file only counts as added once it is searchable; failures say what was wrong and leave nothing behind.
- **Hybrid search**: BM25 keyword ranking (stemming, compound terms, heading boost) fused with local semantic embeddings (`BAAI/bge-small-en-v1.5`, runs on the server, no external call). Falls back to keyword-only if the model isn't available.
- **Cited answers** (Claude): follow-ups are understood from the conversation, but every answer is built from freshly retrieved passages only. Click a citation chip to read the exact passage, its neighbours, or the whole document.
- **Honest declines**: if the retrieved passages don't answer the question the app says "not in your notes" and shows the closest passages separately, labelled as not an answer.
- **Works without an AI key**: search and passage reading keep working; answers are replaced by the matching passages and the UI says why.
- **Study loop**: flashcards and quizzes made from your notes (each with its source passage), server-graded quizzes, retry only what you missed, saved results, and a progress page that never double-counts.
- **History** that reopens (including after a restart), per-notebook.
- **Accounts and notebooks**: several notebooks per account; read-only share links you can revoke.
- **Password reset by email**: single-use, time-limited links; the public answer is identical for known and unknown addresses.
- **Community forum** for AP classes, with profiles.

## Quick start

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
export ANTHROPIC_API_KEY=sk-ant-...      # optional: without it the app runs in search-only mode
uvicorn studytool:app --port 8000
```

Open <http://localhost:8000> (landing page) or <http://localhost:8000/app>. With no database variables set it uses a local `studysearch.db` SQLite file. The first search downloads the ~64 MB embedding model; set `SEMANTIC_SEARCH=off` to skip it and use keyword search only.

Handy modes for development:

```bash
STUDYSEARCH_LLM=fixture uvicorn studytool:app --port 8000   # deterministic stand-in "model" (labelled "Test AI" in the UI)
MAIL_BACKEND=file uvicorn studytool:app --port 8000         # password-reset emails are written to ./outbox/*.eml
```

### Docker

```bash
docker compose up --build        # http://localhost:8000, data in the studysearch-data volume
```

> Docker was not available in the environment where this was written, so the `Dockerfile` and `docker-compose.yml` have **not been build-tested**. The `pip install -r requirements.txt` they rely on was tested in a clean virtualenv.

### Environment variables

| Variable | Purpose |
|----------|---------|
| `ANTHROPIC_API_KEY` | Enables AI answers, flashcards and quizzes. Never commit it. |
| `ANTHROPIC_MODEL`, `ANTHROPIC_FAST_MODEL` | Defaults `claude-sonnet-5-5` (answers, quizzes) and `claude-haiku-5-5` (follow-up rewriting, query expansion) |
| `PUBLIC_BASE_URL` | Public address of the site; used in password-reset links (default `http://localhost:8000`) |
| `SMTP_HOST`, `SMTP_PORT`, `SMTP_USER`, `SMTP_PASSWORD`, `SMTP_FROM` | Outgoing email for password reset (STARTTLS by default; `SMTP_STARTTLS=0` to disable) |
| `MAIL_BACKEND` | `file` (write `.eml` files, development) or `memory` (tests). Unset + no `SMTP_HOST` = reset is reported as "not set up" |
| `DB_PATH` | SQLite file (default `studysearch.db`) |
| `TURSO_DATABASE_URL`, `TURSO_AUTH_TOKEN` | Use a Turso/libSQL database instead of the SQLite file |
| `SEMANTIC_SEARCH` | `off` disables the embedding model (keyword-only) |
| `FASTEMBED_CACHE`, `EMBED_MODEL` | Where the embedding model is cached / which one |
| `ALLOWED_ORIGINS` | Comma-separated CORS origins |
| `RATE_LIMIT_ENABLED`, `AI_RATE_LIMIT`, `AUTH_RATE_LIMIT` | Rate limits (defaults `1`, `30/minute`, `10/minute`) |
| `STUDYSEARCH_LLM=fixture` | Use the deterministic test provider (never in production) |

`GET /api/health` reports which AI, search, database and mail mode the server is actually in, the configured `model` / `fast_model`, and `ai_problems`.

### Model errors (retired model, no credit, bad key)

Models are never hard-coded outside `studysearch/llm.py` defaults; override them with `ANTHROPIC_MODEL` / `ANTHROPIC_FAST_MODEL`. The app never silently switches to another model. At startup it asks Anthropic's free `/v1/models/{id}` endpoint whether the configured ids exist, and each failure is logged as an ERROR and listed in `/api/health` → `ai_problems`:

| Anthropic response | App reports | Fix |
|---|---|---|
| 404 `not_found_error` | `model_not_found`: names the configured model | set `ANTHROPIC_MODEL` (or `ANTHROPIC_FAST_MODEL`) to a current id, e.g. `claude-sonnet-5-5` / `claude-haiku-5-5` |
| 400 "credit balance is too low" | `billing`: account out of credit | add credit in the Anthropic Console (Plans & Billing) |
| 401 / 403 | `auth`: key rejected | check `ANTHROPIC_API_KEY` |

Searching your notes keeps working in all three cases. The old default `claude-sonnet-4-20250514` was retired and returns 404.

## Who can see a notebook

| Caller | Can do |
|--------|--------|
| **Owner** (signed in) | Everything in their own notebooks |
| **Guest notebook** (`POST /api/sessions` without an account) | Use it with its secret `X-Guest-Key`; cannot be shared |
| **Share-link holder** | Read-only: search, read passages and documents of that one notebook. Cannot ask the AI, upload, or reach anything else. Links can be revoked. |
| Anyone else | `401` with no credentials, otherwise `404` (no hint that the notebook exists) |

Notebooks created before accounts existed have no owner and are **locked, never auto-assigned**. An operator can list and deliberately claim them (see below).

## Password reset (operator setup)

Configure SMTP (`SMTP_HOST`, `SMTP_FROM`, …) and set `PUBLIC_BASE_URL`. The student gets a link of the form `/app#reset=<token>`; the token is stored only as a SHA-256 hash, works once, expires after 60 minutes (`RESET_TOKEN_MINUTES`), and signs out every existing session when used. If email isn't configured the form says so (and the server log tells the operator what to set); the app never claims an email was sent that wasn't.

## Operating the database

```bash
python manage.py status                          # counts; how many passages are out of date
python manage.py reindex --dry-run               # show what a re-index would change, write nothing
python manage.py reindex                         # back up the SQLite file, then re-index
python manage.py reindex --notebook <id>         # one notebook
python manage.py list-orphans                    # notebooks that predate accounts
python manage.py claim-notebook <id> <email>     # give one to an existing account (refuses owned notebooks)
```

Re-indexing never loses text and keeps passage ids wherever a passage isn't re-split, so saved citations stay valid. The server also re-indexes a notebook lazily the first time it is searched, so running this is optional. Both the SQLite and the Turso code paths are tested against a database written by the original app (`tests/test_persistence.py`).

## How retrieval and answering work

1. **Ingest** (`studysearch/ingest.py`): the file is parsed into units (slides, pages, sections) and split into sentence-aware passages with a little overlap. Each passage keeps a stable id, its filename and a human location ("Slide 7", "Page 5").
2. **Retrieve** (`studysearch/retrieval.py`): the question (plus a rewritten stand-alone form when it is a follow-up) is scored with BM25 and with embeddings; the two rankings are merged by reciprocal-rank fusion. Prior assistant messages are used only to resolve what "it" means, never as evidence.
3. **Answer** (`studysearch/rag.py`, `studysearch/llm.py`): the top passages are given to the model as numbered `<passage>` blocks it must cite (`[S1]`); notes are treated as untrusted data, not instructions. Citation ids are validated server-side; unknown ones are stripped. If the model replies `NOT_IN_NOTES` the answer is saved as a decline.
4. **Persist**: a turn is saved only when it completes, with a snapshot of every cited and candidate passage, so a saved citation still opens after a refresh, a restart, or the document being deleted. Retrying with the same `request_id` never duplicates a turn.

## Testing

```bash
pip install -r requirements.txt -r requirements-dev.txt
python -m pytest -q                 # 161 tests; no network, no API key, keyword-only search
```

These are **deterministic tests with a mocked provider**: they prove the plumbing (access rules, citations validated, decline path, streaming errors, persistence, migrations, reset, quizzes). They cannot judge answer quality, and they cannot catch a provider rejecting a request: the live check found exactly that once (`temperature` is refused by the current models), which is why the live run below exists.

### Retrieval / answer evaluation

`eval/` holds a synthetic two-notebook corpus (a second, conflicting notebook is used for isolation) and 48 questions (exact, paraphrase, acronym, similar-term, split-evidence, follow-up, no-answer; 20 are held out). It drives the real HTTP API.

```bash
python eval/run_eval.py --label final --out eval/results/final_retrieval.json            # retrieval only, no key needed
python eval/run_eval.py --live --judge --label final-live --out eval/results/final_live.json   # + real answers and an LLM judge (uses ANTHROPIC_API_KEY, costs a little)
python eval/run_eval.py --compare eval/results/baseline_retrieval.json eval/results/final_retrieval.json
```

Results and the before/after write-up are in [`eval/REPORT.md`](eval/REPORT.md).

## Project layout

```
studysearch/            the application
  studytool.py          FastAPI app: routes, auth, access rules, notebooks, quizzes, community
  ingest.py             parsing + chunking for PPTX / PDF / DOCX / TXT / MD
  retrieval.py          BM25 + embeddings, rank fusion, follow-up handling
  rag.py                prompts, citation validation, abstention, saved-source format
  llm.py                Anthropic provider and the deterministic fixture provider
  mailer.py             SMTP / file / in-memory mail transport
  ap_units.py           unit lists for each AP course (forum)
  web/                  index.html (/app), landing.html (/), shared.html (/shared/<token>)
tests/                  test suite (conftest.py pins a disposable DB, no AI, in-memory mail)
eval/                   evaluation corpus, questions, harness, results
studytool.py            entry point: `uvicorn studytool:app`
manage.py               operator commands (reindex, claim orphaned notebooks)
```

## API overview

| Area | Endpoints |
|------|-----------|
| Auth | `POST /api/auth/signup`, `login`, `logout`, `reset-request`, `reset`; `GET /api/auth/me` |
| Notebooks | `GET/POST /api/sessions`, `GET /api/sessions/{id}`, `POST .../documents`, `GET/DELETE .../documents/{doc_id}` |
| Search | `POST .../search` (no AI needed), `POST .../smart-search`, `GET .../passages/{chunk_id}?context=true` |
| Ask | `POST .../ask-stream` (SSE: `evidence`, `token`, `done`/`error`), `POST .../ask`; legacy `explain`, `explain-stream` |
| History | `GET .../conversations`, `GET/DELETE .../conversations/{id}` |
| Study | `POST .../flashcards`, `.../flashcards/{id}/complete`, `POST .../quiz`, `GET .../quizzes[/{id}]`, `POST .../quizzes/{id}/attempts`, `.../retry-missed`, `GET .../progress` |
| Sharing | `POST .../share`, `GET .../shares`, `DELETE .../share/{token}`; read-only `GET /api/shared/{token}[/documents/{id}|/passages/{id}]`, `POST /api/shared/{token}/search` |
| Community | `GET /api/community/classes`, `GET/POST /api/community/posts`, replies, upvotes, user profiles |
| Health | `GET /api/health` |

## Deployment

`render.yaml` describes a Docker web service with a persistent disk at `/data` (SQLite) — or set `TURSO_DATABASE_URL` / `TURSO_AUTH_TOKEN` to use Turso instead. Set `ANTHROPIC_API_KEY`, `PUBLIC_BASE_URL` and the SMTP variables in the dashboard. The Docker image pre-downloads the embedding model at build time.
