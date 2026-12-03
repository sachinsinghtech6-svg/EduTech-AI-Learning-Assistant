# EduTech architecture

## Runtime

EduTech is a Flask application created by `app.create_app`. Blueprints keep
authentication, dashboard, document handling, chat, search, and research
routes separate. `run.py` supports local Flask commands. `main.py` is the
student-friendly Streamlit launcher for local demonstrations; the production
entry point is `wsgi.py`, served by Gunicorn. Production deployments must use
HTTPS at a trusted reverse proxy. Docker Compose is an optional host-neutral
container setup with persistent storage under `/data`.

## PDF-to-answer data flow

1. An authenticated student uploads a PDF through the Documents blueprint.
   The server checks the multipart size, PDF signature, document readability,
   and page limit. Files are stored outside the static directory with private
   generated names.
2. PyMuPDF extracts text and page metadata. The LangChain recursive splitter
   creates page-aware chunks, which are stored in `document_chunks`.
3. The cached Sentence-Transformers service embeds chunk batches, normalizes
   vectors, and stores per-user vector bundles in FAISS. SQLite stores the
   model, dimension, content hash, and vector ID for each chunk; it does not
   store the vector arrays.
4. A chat request is authenticated, CSRF-protected, bounded by question size,
   and reserved in the durable usage ledger before retrieval. A UUID
   `Idempotency-Key` prevents duplicate logical turns and limits retries.
5. Retrieval searches only the student's per-user index. Every hit is checked
   again against current SQL ownership, document state, page metadata, content
   hash, and embedding metadata. Only verified passages enter the prompt.
6. The prompt separates server instructions from untrusted PDF evidence.
   Groq receives the configured model, question, and verified passages. There
   is no silent model fallback. Source markers are mapped to the verified
   records and unknown markers are removed.
7. The user question, assistant response, verified citations, retrieval
   metadata, model identifier, and request key are committed to conversation
   history. Reopening history does not send it to the model in this phase.

## Research evaluation flow

The CLI validates a versioned dataset, verifies answerable references against
a dedicated account's indexed PDFs, and runs the same question set through
baseline and RAG conditions. Each successful or failed condition is saved
before the next call. The allowlisted Research UI reads saved results, accepts
human reviews, derives charts from persisted runs, and exports CSV and a
Markdown summary. The included biology file is an unvalidated template, so it
cannot produce an experiment until its questions and sources are verified.

## Module map

| Area | Modules |
| --- | --- |
| App setup, configuration, DB | `app/__init__.py`, `app/config.py`, `app/database.py`, `app/migrations/` |
| Accounts and dashboard | `app/auth/`, `app/dashboard/` |
| PDF storage and processing | `app/documents/` |
| Embedding and vector search | `app/vectorstore/` |
| Retrieval, prompt, generation | `app/rag/` |
| Chat and history | `app/chat/` |
| Research evaluation | `app/evaluation/` |
| UI | `app/templates/`, `app/static/` |
