# HTTP route reference

All browser forms use Flask-WTF CSRF protection. Authenticated responses are
sent with private/no-store caching. The JSON chat API requires a signed-in
student session and CSRF token. Chat POSTs also require an `Idempotency-Key`
header containing a UUID.

## Pages and forms

| Method and path | Access | Purpose |
| --- | --- | --- |
| `GET /` | Public | Landing page; signed-in students go to the dashboard. |
| `GET, POST /auth/register` | Public | Create an account and sign in. |
| `GET, POST /auth/login` | Public | Authenticate with generic invalid-credential errors. |
| `POST /auth/logout` | Signed in, CSRF | End the session. |
| `GET /dashboard/` | Signed in | Student dashboard. |
| `GET, POST /documents/` | Signed in | List documents and upload a PDF. |
| `GET /documents/{id}/preview` | Document owner | Read a bounded extracted-text preview. |
| `POST /documents/{id}/index` | Document owner, CSRF | Index processed chunks. |
| `POST /documents/{id}/delete` | Document owner, CSRF | Delete document metadata/files and invalidate its index. |
| `GET /chat/` | Signed in | Chat page. |
| `GET, POST /search/` | Signed in | Semantic document search. |
| `GET /health` | Public | Liveness check. |
| `GET /health/ready` | Public | Database and migration readiness check (200 ready, 503 unavailable). |

## Chat JSON API

Get a CSRF token from `GET /api/chat/csrf-token`. Send it in `X-CSRFToken`.

| Method and path | Purpose |
| --- | --- |
| `POST /api/chat/` | Create a conversation and submit its first question. |
| `POST /api/chat/{conversation_id}/messages` | Add a question to an owned conversation. |
| `GET /api/chat/conversations` | List the signed-in student's conversations. |
| `GET /api/chat/conversations/{conversation_id}/messages` | Read an owned conversation. |

Example request:

```http
POST /api/chat/ HTTP/1.1
Content-Type: application/json
X-CSRFToken: <session-bound-token>
Idempotency-Key: 7c03e3d6-ec34-4fd3-a048-06d749e91bf7

{"question":"Ask a question grounded in your uploaded course PDF."}
```

Success returns `success`, `conversation_id`, `answer`, `citations`,
`retrieval`, `model_identifier`, and `replayed`. Errors return
`{"success": false, "error": {"code": ..., "message": ...}}` with an HTTP
status. Common statuses include 400 for invalid JSON/CSRF/key, 401 for no
session, 404 for a resource not owned by the student, 409 for key conflicts or
in-progress duplicate requests, 413 for oversized questions, 429 for quota or
retry limits, and 503/502 for temporary retrieval/provider failures.
Per-user chat requests are capped by `CHAT_MAX_QUESTIONS_PER_DAY` over a rolling
24-hour window; failed generation attempts consume quota and may retry up to
three attempts per key.

## Research routes

All Research routes require a signed-in account whose email is in
`EVALUATION_ADMIN_EMAILS`; write forms require CSRF.

| Method and path | Purpose |
| --- | --- |
| `GET /research/` | Saved-run dashboard and charts. |
| `GET /research/{run_id}` | Question-condition details and reviews. |
| `POST /research/results/{result_id}/review` | Save human rubric values. |
| `GET /research/{run_id}/export.csv` | Export saved condition rows. |
| `GET /research/{run_id}/summary.md` | Export a saved-run summary. |

CLI commands for dataset validation, experiment execution/resume, indexing,
FAISS rebuild, database upgrades, and Groq model verification are documented
in the project README.
