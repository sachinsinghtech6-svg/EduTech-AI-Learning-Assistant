# Phase 7 project audit

Audit scope: the current project tree, Phase 0–6 application modules,
configuration, tests, README, dependency declarations, and deployment files.
`sources/` was treated as read-only and contains no reference files in this
workspace. The project contains an existing ignored SQLite database but no
PDFs.

## Implemented and verified in code

- Student registration, password hashing, sign-in/out, protected dashboard,
  private document ownership, and an allowlisted research area.
- Private PDF upload, PyMuPDF extraction, page-aware chunking, persistent
  chunks, cached Sentence-Transformers embedding service, per-user FAISS
  persistence, semantic retrieval, rebuild, and deletion paths.
- RAG prompt construction with untrusted evidence separation, verified
  ownership/source metadata, Groq client error handling, citation mapping,
  conversation persistence, and chat replay/idempotency.
- Paired baseline/RAG experiment persistence, human review, charts, CSV and
  Markdown export. The supplied dataset is only an unvalidated template; no
  real experimental findings exist.
- Phase 7 added versioned additive DB upgrades, `/health/ready`, production
  configuration checks, security response headers, eight-hour permanent
  sessions, a PDF page cap, durable chat request quota accounting, Gunicorn
  WSGI startup, a non-root Dockerfile, and a persistent-volume Compose setup.

## Issues addressed

- Existing schemas now pass through a migration registry instead of relying on
  untracked one-off `create_all` changes. Additive legacy repairs preserve
  existing users, documents, and messages. A missing legacy `page_count` field
  was found during migration testing and added safely.
- Readiness checks database connectivity and requires every known migration.
- Production rejects placeholder/short secrets, debug mode, and insecure
  session cookies. Security headers include CSP, anti-framing, MIME sniffing
  protection, and referrer policy; authenticated responses are not cached.
- PDF page count is bounded in addition to existing byte-size and validation
  checks. Chat calls are accounted before external work and have per-user
  rolling-day limits and bounded key retries.
- `main.py` is a local Streamlit launcher, not a production server; deployment
  now uses `wsgi.py` and Gunicorn.

## Security findings

Implemented protections include Werkzeug password hashes; normalized and
validated account inputs; Flask-Login route guards; CSRF for browser forms and
chat JSON; SQLAlchemy parameterized queries; document/conversation ownership
scopes; private randomly named uploads; bounded upload size/page count; source
ownership/hash rechecks; JSON evidence framing; escaped template rendering;
chat DOM rendering without `innerHTML`; and no model key in browser code.

Remaining security/operations risks:

- There is no login or registration rate limiter, email verification, password
  reset flow, or account lockout. Do not expose registration publicly without
  an abuse-control plan.
- PDF antivirus scanning is not included. PyMuPDF parsing and page/byte limits
  reduce resource exposure but do not establish that files are harmless.
- Local SQLite, filesystem uploads, and FAISS fit a single-host academic
  demonstration. Multi-instance deployment needs shared durable storage and
  a database/index coordination design.
- API access depends on external Groq account/model entitlements and the
  user's configured request limits. A chat quota does not cap all manual
  evaluation CLI invocations.
- Production must terminate HTTPS at a trusted proxy. Enable forwarded address
  and scheme support only with one known proxy directly in front.

No claim of complete security is made.

## Migration, dependencies, and deployment findings

- The existing SQLite database was checked read-only: one student row, no
  document/chat content, valid integrity/foreign-key state, and no orphan rows.
  Its schema has no migration registry. A temporary copy accepted both
  migrations and preserved the student; the original was not changed. See
  [database procedures](database.md).
- `pip check` reported no broken requirements in the available virtual
  environment. The local environment does not have `groq` or
  `sentence-transformers`, although both are declared in `requirements.txt`.
  Real inference/embedding service calls were not performed.
- No Docker or Podman executable is installed, so the container image and
  Compose runtime could not be built or launched here. YAML syntax is checked
  separately as part of the final validation.
- No production deployment host was specified. The supplied WSGI/container
  instructions are host-neutral; host-specific deployment waits for a target.

## Known gaps and blockers

- OCR for scanned/image-only PDFs is not implemented.
- Real Groq and Sentence-Transformers integrations remain environment- and
  credential-dependent; current end-to-end verification uses deterministic
  embeddings and a mocked Groq provider.
- No representative reference PDFs were supplied, so no real model answer
  review, benchmark, or research result can be reported.
- The app's single-host persistence model needs coordinated backups. SQLite,
  private uploads, and FAISS must be backed up together.
