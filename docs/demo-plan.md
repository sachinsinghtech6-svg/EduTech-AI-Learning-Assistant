# Academic demonstration plan

## Preparation

- Install requirements, configure a private `SECRET_KEY`, and run the database
  migration command.
- Confirm the configured embedding model can load and the Groq model is
  available to the configured account. Model availability may require an
  eligible Groq plan; EduTech does not silently switch models.
- Prepare a copyright-cleared, text-searchable course PDF with a few known
  facts and page numbers. The project workspace currently has no reference PDF,
  so no content-specific sample question is pre-verified.
- If demonstrating research, prepare a separate dedicated corpus account and a
  validated question dataset first. The shipped dataset template is not runnable.

## Walkthrough checklist

1. Register a student and show the protected dashboard.
2. Explain dashboard document, processing, indexing, and study-activity status.
3. Upload the prepared PDF; show private document handling and page metadata.
4. Index it; explain chunking, sentence embeddings, and the student's FAISS
   index.
5. Ask a question whose answer you have verified in the uploaded document.
6. Inspect the answer's source citation, filename, and page. Explain that a
   citation match identifies a retrieved passage; human review is still needed
   to judge whether it supports each claim.
7. Refresh or reopen the saved conversation and show its persisted messages.
8. If using a validated corpus, run or reopen a baseline-versus-RAG evaluation.
   Show saved run configuration, review rubric, charts, and CSV/Markdown export.
9. Delete the demonstration PDF and confirm it is no longer retrievable.
10. Sign out and show that protected pages and chat endpoints require login.
11. Close by describing OCR, model-access, rate-limit, and research limitations.

## Brief explanation of design choices

- **Sentence-Transformers** maps questions and passages into semantic vectors.
- **FAISS** searches those vectors efficiently and is persisted per student.
- **RAG** retrieves course evidence before generation so answers can be
  grounded in the student's uploaded material and cited.
- **LLaMA-3.3** is the configured requested model when Groq grants access; model
  identifiers and account eligibility can change, so verify before presenting.
- **Groq API** provides hosted inference without bundling a large LLM locally.
- **Comparative evaluation** saves a paired no-context baseline and RAG result
  for the same validated question, then relies on human review for answer
  quality and claim support.

## Acceptance checklist

- [ ] Account registration, login, logout, and protected-route behavior work.
- [ ] PDF upload, extraction, chunking, indexing, retrieval, and deletion work.
- [ ] A mocked end-to-end test exercises persistence, citations, and history.
- [ ] A live model answer is shown only after a human verifies its source.
- [ ] Any research dashboard contains saved real experiment data, not mock
  values; otherwise say research results are pending.
- [ ] Deployment uses persistent storage and HTTPS, with secrets kept private.
- [ ] Limitations and remaining operational risks are stated accurately.
