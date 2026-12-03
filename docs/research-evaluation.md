# Research evaluation support

## Current status

No real research experiment has been run. The project directory contains no
reference PDFs, and `app/evaluation/datasets/biology-v1-template.json` is
explicitly an unvalidated example set. Research results, accuracy comparisons,
confidence intervals, and performance claims are therefore pending.

## Reproducible evaluation procedure

1. Create a versioned dataset from the supplied template. Validate every
   question, reference answer, answerability label, and exact source PDF/page
   range against the designated documents. Use 1–30 unique question IDs and
   set the dataset and all questions to verified status.
2. Create a dedicated student account holding only the evaluation PDFs; process
   and index them. Set `EVALUATION_CORPUS_USER_ID` to that account's numeric ID.
3. Configure an allowlist of researcher emails in `EVALUATION_ADMIN_EMAILS`.
4. Run dataset validation and verify corpus references before model calls.
5. Run the paired baseline/RAG experiment, record the run ID, dataset SHA-256,
   Git revision, configured model, embedding model, corpus, and settings. Resume
   interrupted runs using the same dataset and settings.
6. Have reviewers score generated answers with the same rubric for both
   conditions. Enter claim counts only after defining what counts as a factual
   claim and applying that definition consistently.
7. Export CSV and Markdown from the saved run. Check exported rows against the
   run detail page and retain the dataset and review protocol with the report.

## Metrics and limits

- Correctness, relevance, and completeness are human scores from 1–5.
- Groundedness and citation support are RAG-only human scores from 1–5.
- Citation identifier validity is an automatic reference-integrity check; it
  does not establish that the source supports the nearby claim.
- Unsupported-claim rate is pooled unsupported factual claims divided by
  pooled factual claims assessed. Missing reviews are excluded.
- Latency is measured in milliseconds; the RAG total includes retrieval.
- Paired differences use question IDs with reviews in both conditions and a
  deterministic 2,000-resample paired bootstrap interval. No significance test
  is performed.
- Groq token counts are shown only when reported. Cost is unavailable without
  reliable provider price data.

The UI does not infer rubric scores from generated text. A small, manually
reviewed dataset is corpus-specific, and reviewer judgment is subjective.
Low-temperature generation can still vary. Results from one run do not prove
that RAG improves answers in general.
