# Phase 7 test and verification report

## Final run

- Environment: project `.venv`, Python 3.11.15, pytest 9.2.0.
- `python -m pytest -q`: **129 passed, 2 skipped, 0 failed, 0 errors** in
  12.41 seconds.
- Five warnings were emitted by PyMuPDF's SWIG bindings (`SwigPyPacked`,
  `SwigPyObject`, and `swigvarlink` deprecation warnings).
- Skips: optional Sentence-Transformers model download, enabled with
  `EDUTECH_RUN_MODEL_TESTS=1`; optional live Groq test, enabled with
  `EDUTECH_RUN_GROQ_INTEGRATION=1` and credentials.
- `compileall` for `app` and `tests`: passed.
- `node --check` for `app.js`, `chat.js`, and `evaluation.js`: passed.
- PyYAML parsed `compose.yaml` and confirmed the web service and named volume.
- `pip check`: no broken requirements.
- Flask app-factory startup: 0.58 seconds in one local measurement; this is a
  single cold-process observation, not a performance benchmark.
- Secret-pattern scan found no Groq-key-shaped values in source files; local
  environment files were excluded from the scan and were not read.
- A copy of the existing SQLite database accepted both migrations while
  preserving the single account; the original database was not modified.

## Coverage

The suite is organized as unit and application integration tests under
`tests/`. It uses a fresh temporary SQLite database and temporary upload,
cache, and FAISS directories per test. Coverage includes authentication and
CSRF, ownership isolation, PDF processing, chunks, embedding validation,
FAISS search/persistence/rebuild/deletion, RAG prompts and citations, chat
history/idempotency, evaluation dataset/metrics/routes/exports, migration
safety, production configuration, and health/readiness checks.

`tests/test_end_to_end_workflow.py` simulates the full account → upload →
extract/chunk → deterministic embedding → local FAISS save/reload → mocked Groq
answer → citation/history → delete/retrieval invalidation → logout journey.
It does not verify a live model or embedding download.

## Environment limits

- The optional model-download test is skipped unless
  `EDUTECH_RUN_MODEL_TESTS=1` and may need network access.
- The live Groq integration test is skipped unless
  `EDUTECH_RUN_GROQ_INTEGRATION=1` and a valid private API key is configured;
  it may incur provider usage charges.
- Docker/Compose execution cannot be verified on this machine because neither
  Docker nor Podman is installed.
- PDF extraction/chunking, embedding, FAISS retrieval, and live model latency
  were not benchmarked against representative course PDFs. No reference PDF
  was supplied and the local environment lacks `sentence-transformers` and
  `groq`; no live provider call or research run was made.
- Docker/Compose execution cannot be verified on this machine because neither
  Docker nor Podman is installed. Gunicorn is declared in requirements but is
  not installed in the local virtual environment, so production server startup
  was not exercised.
