# EduTech — AI Learning Assistant

EduTech includes student accounts, a personalized dashboard, private PDF
management and text extraction, page-aware chunks, embeddings, per-student
FAISS indexes, semantic search, and a document-grounded chat workspace backed
by Groq chat completions. Conversation history and verified source citations
are persisted for each student. Phase 6 adds a separately stored baseline/RAG
experiment runner, manual review workflow, and restricted research dashboard.

Phase 7 deployment and review references:
[architecture](docs/architecture.md) · [database and recovery](docs/database.md)
· [HTTP API](docs/api.md) · [project audit](docs/project-audit.md) ·
[testing report](docs/testing-report.md) · [research evaluation](docs/research-evaluation.md)
· [demonstration plan](docs/demo-plan.md).

## Requirements

- Python 3.11 or newer
- Dependencies listed in `requirements.txt`

## Install

From the project root, create and activate a virtual environment:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Create `.env` from the example only if you do not already have one, then set a
random `SECRET_KEY` and a Groq API key. Create a Groq account, select a project,
and create a project key in the [Groq Console](https://console.groq.com/keys).
Never commit `.env` or real credentials.

```bash
if [ ! -f .env ]; then cp .env.example .env; fi
```

Keep `GROQ_API_KEY` in this server-side `.env` file. It is never sent to the
browser. `GROQ_MODEL` is configurable and defaults to
`llama-3.3-70b-versatile`; check your account's access before asking a question.
Groq currently lists that model for Enterprise use; its deprecation for free
and developer tiers took effect on August 16, 2026. The recommended Chat
Completions alternative is `openai/gpt-oss-120b`; set it explicitly in
`GROQ_MODEL` if your account cannot use Llama 3.3. EduTech never switches models
automatically. See Groq's [model list](https://console.groq.com/docs/models)
and [deprecation notice](https://console.groq.com/docs/deprecations).

## Run

Initialize the database once, then launch the Streamlit entry point:

```bash
flask --app run.py init-db
streamlit run main.py
```

Streamlit opens at <http://localhost:8501/>. Select **Open EduTech** to visit
the Flask student portal at <http://127.0.0.1:5050/>. The Streamlit launcher
also checks and upgrades the database on startup.

## Student portal

Register or log in to reach the dashboard, upload and manage private PDFs, run
semantic search, and open **AI Chat**. The chat workspace can start and reopen
saved conversations, submit questions to the authenticated RAG API, and show
verified source excerpts with links to the protected extracted-text preview.
On phones, use **Conversation history** to open or close the saved-chat drawer.
The question box sends on Enter and inserts a new line with Shift+Enter.

## PDF processing and indexing

Students upload PDFs from **Documents**. Files are limited to 15 MB by default
(`MAX_UPLOAD_SIZE_MB`) and remain outside the static web directory under
`instance/private_uploads/`. Set `PRIVATE_UPLOAD_FOLDER` to an absolute private
directory to change the storage location.

PyMuPDF extracts text page by page. Scanned pages with no selectable text need
OCR, which is not included in this phase. LangChain's recursive character
splitter creates page-preserving chunks with a default 3,000-character size
and 300-character overlap. These character counts only approximate a token
range; they are not exact token counts. Use `PDF_CHUNK_SIZE` and
`PDF_CHUNK_OVERLAP` to change them.

The default embedding model is
`sentence-transformers/all-MiniLM-L6-v2`. It produces 384-dimensional vectors.
The model is loaded once per application process and downloaded from the model
hub on the first indexing or search operation. Later runs reuse the local model
cache. Set `EMBEDDING_CACHE_DIR` to choose a cache location, or set
`EMBEDDING_MODEL` to another compatible Sentence-Transformers model; the
application reads that model's dimension at runtime and rebuilds indexes when
the model configuration changes. The model's published card describes its
384-dimensional sentence vectors and semantic-search use ([model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)).

Indexing is tracked separately from PDF extraction. Use **Index for search**
on a processed document to index its current chunks. Semantic search also
synchronizes the signed-in student's processed documents before searching, so
the first search may download the model and take longer. Batch size is
configurable with `EMBEDDING_BATCH_SIZE`.

## FAISS design and storage

Each student has an internal numeric directory such as
`instance/faiss_indexes/user-12/index.npz`. A bundle contains the FAISS index
and its chunk-ID mapping together and is replaced atomically. Directories and
files are private to the local application user. The database stores compact
index metadata (model, dimension, content hash, stable FAISS ID, and indexing
time), not embedding arrays.

The index uses `IndexIDMap2(IndexFlatIP)` for exact inner-product search. The
application L2-normalizes document and query vectors, so these inner-product
scores are cosine similarities. A relevance threshold is optional and disabled
by default: cosine cutoffs depend on the embedding model and course material.
Calibrate a threshold on representative questions and passages before setting
`FAISS_RELEVANCE_THRESHOLD` (range `-1` to `1`). `FAISS_TOP_K` defaults to 5.

Indexes are separated by user. Retrieval also checks current SQL ownership,
document processing state, chunk hashes, and embedding metadata before it
returns any passage text. When a document is deleted, its user's index bundle
is invalidated; remaining documents are re-indexed on the next search.

## Index commands

The authenticated Documents page offers per-document indexing. Trusted
maintenance commands can index or rebuild one student, or all students if
`--user-id` is omitted:

```bash
flask --app run.py index-documents --user-id 12
flask --app run.py rebuild-faiss-index --user-id 12
flask --app run.py rebuild-faiss-index
```

Rebuilds use processed chunk records from SQLite as the source of truth.
Missing or corrupted bundles are rebuilt during the next indexing/search
operation. Back up the SQLite database, private uploaded PDFs, and
`instance/faiss_indexes/` together if you need to preserve student data and
indexes; generated files are ignored by Git. See [database and recovery](docs/database.md).

## RAG questions and conversations

The Phase 4 backend reuses Phase 3 semantic retrieval. It synchronizes and
searches only the signed-in student's index, checks each hit again against
current document ownership and chunk metadata, removes overlapping passages,
and builds a bounded prompt. Uploaded passages are passed as untrusted JSON
evidence, separate from the system instructions. Groq receives only the
question and verified retrieved passages; conversation history is saved for
reopening but is not added to the model prompt in this phase.

Before sending a question, verify the configured model with the local server:

```bash
flask --app run.py check-groq-model
```

This checks model access using the `GROQ_API_KEY` in the current environment
and reports the account-visible context and output limits. The request uses the
Groq Python SDK's Chat Completions API with `max_completion_tokens`, a 60-second
timeout by default, and one bounded retry for transient timeouts, connection
errors, server errors, and rate limits. Authentication or model errors are
returned clearly; they do not trigger a model fallback.

The JSON endpoints require an authenticated browser session and a Flask-WTF
CSRF token. Get a token from `GET /api/chat/csrf-token`, then include it in the
`X-CSRFToken` header and send a UUID `Idempotency-Key` with each POST. Reusing
the same key and question safely returns the saved result; reusing it for a
different question returns a conflict.

| Operation | Endpoint | Request |
| --- | --- | --- |
| Get CSRF token | `GET /api/chat/csrf-token` | Authenticated session |
| Start a conversation | `POST /api/chat/` | `{"question":"Explain photosynthesis"}` |
| Continue a conversation | `POST /api/chat/{conversation_id}/messages` | `{"question":"What role does chlorophyll play?"}` |
| List your conversations | `GET /api/chat/conversations` | Authenticated session |
| Read one conversation | `GET /api/chat/conversations/{conversation_id}/messages` | Authenticated session |

A successful POST returns `conversation_id`, `answer`, `citations`, and
`retrieval` fields. Citations are separately mapped from answer markers such as
`[S1]` to the verified document ID, filename, page or page range, chunk ID, and
passage excerpt. Unknown source markers are removed. A marker mapped to a real
passage still needs human or evaluation checks to confirm it supports the
nearby claim.

For example, a request after signing into the portal looks like this:

```http
POST /api/chat/ HTTP/1.1
Content-Type: application/json
X-CSRFToken: <session-bound-token>
Idempotency-Key: 7c03e3d6-ec34-4fd3-a048-06d749e91bf7

{"question":"How does photosynthesis store energy?"}
```

If retrieval finds no permitted evidence, the API returns a saved insufficient-
context response without calling Groq. If model generation fails, it saves no
partial successful turn. Each follow-up question is retrieved independently;
students should include enough detail for retrieval until conversation-aware
question rewriting is added in a later phase.

Troubleshooting: a 401 from the model check means the key is invalid or
revoked; a 403/404 means the configured model is inactive or unavailable to
the key's account; a 429 means the project is rate limited and EduTech retries
once when the provider marks the request as transient. If the SDK is missing,
activate the project virtual environment and reinstall `requirements.txt`.

## Tests

Run the unit and integration suite with:

```bash
pytest
```

Embedding and retrieval unit tests use deterministic small vectors and do not
download the model. To run the optional real-model embedding check, set
`EDUTECH_RUN_MODEL_TESTS=1`; it downloads the configured model on first use.
Groq tests are mocked by default. To make a real, billable API check, configure
`GROQ_API_KEY` and set `EDUTECH_RUN_GROQ_INTEGRATION=1` explicitly.

## Research evaluation (Phase 6)

The evaluation runner compares a no-context baseline with the existing RAG
retrieval and generation path. Both conditions receive identical validated
question wording and use the configured `GROQ_MODEL`, the same temperature, and
the same output-token limit. Baseline answers use the fixed
`edutech-baseline-v1` prompt; RAG answers use the existing verified-evidence
prompt. Requests run sequentially, with a configurable delay. No model call is
made at application startup or by opening the dashboard.

### Prepare and verify a dataset

The project includes
[`biology-v1-template.json`](app/evaluation/datasets/biology-v1-template.json)
with 25 illustrative questions. No reference PDF was supplied for Phase 6, so
every row is explicitly marked `needs_validation`, has no reference answer or
page source, and is not runnable. Replace or verify each example against the
PDFs that belong to the designated evaluation corpus. Do not mark a row
verified until a reviewer has checked the reference answer and every cited
filename and page in the source PDF.

Copy the template, then edit the copy:

```bash
cp app/evaluation/datasets/biology-v1-template.json app/evaluation/datasets/biology-v1.json
```

Use a unique stable `question_id`, identical question text across both
conditions, a factual/conceptual/explanatory/evidence-check category, an
answerability value (`answerable` or `unanswerable`), a verified `reference_answer`,
and `validation_status: "verified"`. For answerable items, add one or more
`expected_sources` with the exact PDF `document_filename`, `page_start`, and
`page_end`; for unanswerable items, leave the source list empty and document
that the designated corpus does not support the answer. Set `is_example` to
false for every validated row and the dataset-level `status` to `validated`.
Each runnable file must have 1–30 unique questions; the recommended research
set is 25–30.

Validate the JSON schema and verified references before spending API calls:

```bash
flask --app run.py validate-evaluation-dataset --dataset app/evaluation/datasets/biology-v1.json
```

The evaluation corpus must be a dedicated account whose processed and indexed
PDFs are the only corpus material. Set its numeric database user ID in
`EVALUATION_CORPUS_USER_ID`. The runner checks every answerable question's
filename and page range against that user's processed/indexed documents. Set
`EVALUATION_ADMIN_EMAILS` to a comma-separated list of accounts allowed to
inspect results and submit human reviews. With no allowlisted emails, research
routes are denied to all users. Do not use an ordinary student's private
documents as the corpus.

Register a separate account in the portal, upload only the reference PDFs to
that account, wait for processing, then index each document from its Documents
page. Find the account's numeric ID in the application shell and place it in
`.env`:

```bash
flask --app run.py shell
```

```python
from app.models import User
[(user.id, user.email) for user in User.query.order_by(User.id).all()]
```

The corpus rejects duplicate original PDF filenames because page references
would otherwise be ambiguous. The separate account must contain only the PDFs
used to prepare the dataset.

### Run or resume an experiment

Configure `GROQ_API_KEY`, `GROQ_MODEL`, `EVALUATION_CORPUS_USER_ID`, and a
dedicated corpus before starting. The default request delay is one second and
the maximum run size is 30 questions. To override the delay for a run:

```bash
flask --app run.py evaluate --dataset app/evaluation/datasets/biology-v1.json --delay-seconds 1
```

The command prints the saved run ID. If interrupted, resume it with the same
dataset bytes, model, and corpus:

```bash
flask --app run.py evaluate --dataset app/evaluation/datasets/biology-v1.json --resume-run 1
```

Successful question-condition pairs are not generated again; failed pairs are
retried in place. Each answer or failure is committed before the next request.
The unique run/question/condition constraint prevents duplicate rows. The run
stores the dataset SHA-256, model, embedding model, retrieval settings,
generation settings, timings, and provider-reported token counts. Price data
is marked unavailable unless the provider supplies a reliable price field.

### Inspect, review, and export

Run the portal with the regular Streamlit launcher, then sign in as an
allowlisted account and open **Research**:

```bash
streamlit run main.py
```

The dashboard selects saved runs, reports successful/failed request counts,
shows chart sample sizes and question-level results, and downloads CSV and a
Markdown summary. It contains no static demonstration values. Failed answers
cannot be scored. Researchers can inspect the reference answer, both generated
answers, retrieved passages, citations, token usage, and latencies, then enter
human scores and claim counts per condition. The CSV includes successful and
failed attempts, with a status column; spreadsheet formula-like text is
escaped.

### Metric definitions and interpretation

- **Correctness, relevance, completeness:** human 1–5 scores using the rubric
  on the question detail page. Correctness is judged against the verified
  reference; relevance tests whether the question was answered; completeness
  checks coverage of required points. They are not automatically inferred
  from semantic similarity.
- **Groundedness:** human 1–5 RAG-only score for whether claims are supported by
  retrieved passages. Baseline groundedness is not applicable, not zero.
- **Citation identifier validity:** automatic RAG check that emitted `[S#]`
  markers refer to retrieved source records. No marker and baseline are N/A.
  **Citation semantic support** is a separate human 1–5 review.
- **Unsupported-claim rate:** pooled human-marked unsupported factual claims
  divided by pooled factual claims assessed, using the same denominator rule
  for both conditions. Missing reviews are excluded, not imputed.
- **Latency:** monotonic-clock elapsed time in milliseconds. The RAG total
  includes retrieval; retrieval and generation time are also recorded
  separately. Mean and median are shown; p95 is available only at `n >= 20`.
- **Paired comparison:** the dashboard pairs question IDs that have human
  scores under both conditions. It reports mean RAG-minus-baseline difference
  and a deterministic 2,000-resample paired-bootstrap 95% interval. No
  significance test is performed and no causal improvement is claimed.
- **Token usage and cost:** tokens are shown only when reported by Groq; exact
  cost remains unavailable without reliable price metadata.

Use the same verified dataset, model, corpus, settings, and software revision
when reproducing a run. Low temperature reduces but does not remove model
variation. Small question sets are corpus-specific and have limited
generalizability; manual review is subjective and should be conducted by
reviewers using the same rubric. A score difference is not proof that RAG will
improve every future answer.

Set `SESSION_COOKIE_SECURE=true` when serving over HTTPS; it stays `false` for
local HTTP development.

## Production deployment preparation

`streamlit run main.py` is the local demonstration launcher. Production runs
the Flask WSGI application through Gunicorn; do not use Flask's debug server
for production. Keep the SQLite database, PDFs, and FAISS data on durable
storage, and terminate public traffic at an HTTPS proxy.

### Local production-mode WSGI

Install the project requirements, then configure a private secret of at least
32 characters, HTTPS cookies, and the durable data paths in the service
environment. `GROQ_API_KEY` is required only for live generation. For example,
set `APP_ENV=production`, `SESSION_COOKIE_SECURE=true`, and a private
`SECRET_KEY` in the service environment, then run:

```bash
flask --app run.py db-upgrade
gunicorn --workers 1 --threads 4 --bind 127.0.0.1:8000 wsgi:app
```

Place a TLS-terminating reverse proxy in front of port 8000. Set
`TRUST_PROXY_HEADERS=true` only when exactly one trusted reverse proxy is
directly in front of Gunicorn. If Gunicorn is directly exposed without HTTPS,
secure session cookies will not work and the app must not be used for student
accounts.

### Docker Compose

The included `Dockerfile` runs as a non-root user, and `compose.yaml` provides
a named persistent volume for the SQLite database, private uploads, FAISS
indexes, and model cache. Create a deployment `.env` file with a strong private
`SECRET_KEY`; optionally set `GROQ_API_KEY`, `GROQ_MODEL`, and storage/quota
settings. Do not commit that file. `APP_ENV` defaults to production and secure
cookies default to enabled.

With Docker Engine and the Compose plugin installed, build and migrate before
starting the web service:

```bash
docker compose build
docker compose run --rm web flask --app run.py db-upgrade
docker compose up -d
```

Configure the external HTTPS proxy to forward to the configured host port
(8000 by default). Verify `https://your-host/health/ready` returns
`{"status":"ready"}`. The Compose healthcheck probes this endpoint from
inside the container. Keep one app instance and one worker with this SQLite and
local FAISS design. Set `EDUTECH_VOLUME_NAME` if the persistent volume needs a
deployment-specific name. See [database and recovery](docs/database.md) for
backup, restore, and FAISS rebuild steps.

Before an upgrade, back up the persistent volume and retain the previous
container image/tag. To roll back, stop the new service, restore the complete
pre-upgrade data backup if the database migration must be reversed, redeploy
the prior image, then verify readiness. Schema downgrade commands are not
provided.

This is host-neutral preparation only. No public deployment has been made;
choose a deployment host before adding host-specific settings. The container
image was not built in this environment because Docker and Podman are not
installed.

## Known limitations

- Scanned PDF pages need OCR, which is not included.
- The prompt budget uses conservative UTF-8 sizing rather than the provider's
  tokenizer; the configured model context window is also checked before call.
- Relevance thresholds should be calibrated against the student's course
  material. If no threshold is configured, all top-k cosine matches may be
  used as context.
- Source labels are validated against retrieved records, but citation support
  accuracy still needs a separate evaluation set.
- Chat history is available to reopen but is not yet added to the model prompt;
  include enough detail in each question for retrieval to find relevant text.
- Login and registration do not yet have rate limiting or PDF malware scanning;
  see the [project audit](docs/project-audit.md) before exposing the service.
