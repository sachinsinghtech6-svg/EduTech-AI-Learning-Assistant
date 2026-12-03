# Database, migrations, and recovery

## Tables and relationships

| Table | Purpose and key relationships |
| --- | --- |
| `users` | Student accounts with unique email and password hash. Owns documents, conversations, usage rows, and embeddings. |
| `documents` | Private PDF metadata and extraction/indexing state; belongs to a user. |
| `document_chunks` | Ordered text and page ranges; belongs to a document. |
| `chunk_embeddings` | Unique chunk-to-user FAISS metadata, including model, dimension, hash, and vector ID. Vector arrays live in FAISS files. |
| `conversations` | Student-owned chat sessions. |
| `messages` | User and assistant turns; assistant rows may hold citation/retrieval JSON and idempotency metadata. |
| `chat_request_usage` | Per-user UUID reservation, attempt count, status, and timestamps for retry safety and rolling 24-hour chat quota. |
| `evaluation_runs` | Dataset/model/settings snapshot and corpus owner for an experiment. |
| `evaluation_results` | One unique question-condition record per run; holds generated output, errors, timings, and optional human scores. |
| `schema_migrations` | Applied migration version registry. |

User deletion cascades owned PDFs, chunks, conversations, chat usage, and
embeddings. Deleting a conversation cascades messages; deleting a document
cascades chunks and their embedding metadata. Evaluation results cascade with
their run. A run restricts deletion of its corpus owner; reviewer/creator
references become null if those users are removed.

SQLite foreign-key enforcement is enabled on application connections. FAISS
bundles and private PDF files are filesystem data, so SQLite backups alone are
not a complete backup.

For local development, stop Streamlit/Flask first, then copy the database and
any data directories that exist. Adjust these paths if the environment uses
custom `PRIVATE_UPLOAD_FOLDER` or `FAISS_INDEX_DIR` values:

```bash
mkdir -p backups/edutech
cp -p instance/edutech.sqlite3 backups/edutech/
if [ -d instance/private_uploads ]; then cp -a instance/private_uploads backups/edutech/; fi
if [ -d instance/faiss_indexes ]; then cp -a instance/faiss_indexes backups/edutech/; fi
```

To restore, stop the app, preserve the current `instance/` directory, copy the
saved SQLite file and data directories back to their configured locations, run
`db-upgrade`, and verify the application before allowing logins again.

## Migration procedure

The migration registry is additive and runs in order:

- `0001_phase0_to_phase6` applies safe legacy column additions and creates
  missing Phase 0–6 tables while retaining existing rows.
- `0002_chat_request_usage` creates the request usage table and backfills
  completed request keys from existing assistant messages.

Before a production migration, stop writes and make a complete backup. Test
the migration against a restored copy first. Then run:

```bash
flask --app run.py db-upgrade
```

For Compose, run `docker compose run --rm web flask --app run.py db-upgrade`
after the image is built and before starting the service. The command reports
applied versions and is safe to repeat. There is no automatic downgrade;
restore the pre-migration backup to roll back a schema change. Do not delete
the database or use `drop_all()` on a populated deployment.

## Backup and restore

Back up these items together:

- SQLite database (`edutech.sqlite3` or `/data/edutech.sqlite3`)
- Private PDF directory (`PRIVATE_UPLOAD_FOLDER`)
- FAISS index directory (`FAISS_INDEX_DIR`)
- Optional embedding model cache, if avoiding a later model download matters

For a consistent filesystem snapshot, stop the app first. For Compose using the
default named volume, one portable example is:

```bash
docker compose stop web
mkdir -p backups
docker run --rm \
  -v edutech-data:/data:ro \
  -v "$PWD/backups:/backup" \
  alpine:3 sh -c 'tar -C /data -czf /backup/edutech-data.tgz .'
docker compose start web
```

Keep the archive outside the application volume and protect it as sensitive
student data. For restoration, stop the app, preserve a copy of the current
volume, extract the archive into the selected persistent volume, run
`db-upgrade`, and start the app. Test the restored site and check `/health/ready`
before directing users to it.

If the SQLite database and PDFs are intact but FAISS files are lost or
corrupted, rebuild from persisted chunks and embedding metadata:

```bash
flask --app run.py rebuild-faiss-index --user-id 12
```

Omit `--user-id` to rebuild every user's index. This requires the configured
Sentence-Transformers model to be available and may download it on first use.
If uploaded PDFs are lost, the database cannot reconstruct their original
bytes; restore the private upload backup. If only the embedding cache is lost,
the application can download it again when network/model access is available.

## Data integrity checks

The existing `instance/edutech.sqlite3` was inspected read-only. It passed
SQLite integrity and foreign-key checks; it contains one student account and
no documents, chunks, conversations, or messages. The orphan checks for chunks,
embeddings, messages, and evaluation results all returned zero. It does not yet
have a `schema_migrations` table. To preserve that account, an exact copy was
migrated in a temporary directory: both registered migrations applied, the
account count remained one, no foreign-key violations appeared, and the
original file was not modified.

The automated suite also exercises a populated legacy SQLite migration,
preserves student/document/conversation/message rows, checks migration reruns
and usage-ledger backfill, and walks upload/index/delete through the mocked
end-to-end workflow. Back up the existing database before applying `db-upgrade`
to it.
