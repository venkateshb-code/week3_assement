# Task 4 - Decision Framework and Technical Proposal

## A. Solution Decision Framework

| Problem | Input type | Output type | Constraints | Recommended tool | Human review / AI should NOT be used |
|---|---|---|---|---|---|
| GST calculation on invoices | Structured invoice fields: taxable value, GST rate, line items, state/place of supply | Exact tax amounts, totals, validation flags | High accuracy; low latency; calculation must be explainable and auditable | Deterministic rules and decimal arithmetic, not ML/LLM. Validate GST rate and invoice schema. | Human/accounting review for exceptions, disputed classification, missing fields, or legal interpretation. Do not use an LLM to calculate final tax. |
| Current leave balance of an employee | Structured HRIS records: opening balance, accruals, approved leave, adjustments | Numeric available balance with as-of date and transaction breakdown | Real-time, privacy-sensitive, exact; role-based access | Authenticated HRIS/API query plus deterministic calculation | Human HR review for disputed adjustments or policy exceptions. Do not let an LLM guess balances or access records without authorization. |
| Ranking resumes for a role | Resume text/documents plus job criteria and required qualifications | Ranked shortlist with criterion-level evidence and scores | Fairness, explainability, privacy, moderate latency | Rules-based eligibility checks plus NLP/ML-assisted matching; LLM may extract evidence, but ranking should be validated and monitored | Recruiter must review every shortlist and make decisions. Do not use AI as the sole hiring decision-maker or infer protected traits. |
| Answering questions from a 60-page contract | Contract PDF/text, user question, page/section metadata | Answer with exact quotations or paraphrases and page/section citations | High factuality, traceability, access control; moderate latency and token cost | Retrieval-Augmented Generation (RAG): parse, chunk, embed, retrieve relevant passages, answer only from retrieved text with citations | Legal professional reviews consequential interpretations. If no supporting passage is retrieved, say “not found in the contract”; do not invent clauses or provide final legal advice. |
| Forecasting next month's sales | Historical sales time series plus calendar, promotions, pricing and seasonality features | Forecast with prediction interval and drivers | Accuracy, refresh cadence, explainability, data volume/quality | Time-series baseline (seasonal naïve) then compare statistical/ML model such as SARIMA or gradient boosting | Sales/finance reviews assumptions and unusual events. Do not use an LLM alone to calculate numeric forecasts; avoid forecasting if history is insufficient or unstable. |

### Decision summary
- Use deterministic software for exact arithmetic and authoritative system-of-record lookups.
- Use ML when patterns must be learned from historical examples and there is enough representative, quality data.
- Use RAG for question answering over a bounded document set where answers must be grounded in source passages.
- Keep humans accountable for high-impact decisions such as hiring and legal interpretation.
- “AI should NOT be used” means do not use generative AI as the source of truth for exact calculations, private live balances, or unsupported legal conclusions. AI may assist with extraction or navigation only when validated.

## B. One-page Technical Proposal: Contract Question Answering

**Project:** Grounded question-answering assistant for a 60-page contract

### Problem
Employees need to locate and understand clauses in a 60-page contract. Manually searching takes time, while a general-purpose chatbot may answer from outside knowledge, overlook exceptions, or invent clause details. The system must answer from the supplied contract and show where each answer came from.

### Recommended approach
Build a small Retrieval-Augmented Generation (RAG) application:
1. Extract text from the PDF and preserve page numbers, headings, and section identifiers.
2. Split text into overlapping chunks aligned to clause/section boundaries (initially about 500–800 tokens with 80–120 token overlap).
3. Create embeddings for each chunk and store them with page/section metadata in a vector index.
4. For a question, retrieve the top relevant chunks using semantic similarity; optionally combine keyword/BM25 retrieval with vector search.
5. Send only the question and retrieved passages to the LLM with a strict instruction to answer solely from those passages.
6. Require citations for every material claim. If evidence is missing or conflicting, respond that the contract does not provide a clear answer and route the question to Legal.
7. Log questions, retrieved passages, feedback, and failures with appropriate access controls.

### Data requirements
- The approved, current contract PDF (including appendices and amendments).
- Reliable text extraction with page numbers, section headings, and tables retained.
- A test set of at least 50 representative questions with verified answers and supporting page/section references; include unanswerable and ambiguous questions.
- Permission rules identifying which employees may access the contract and query logs.

### Evaluation metric and target
- **Answer correctness:** at least 90% on the human-reviewed test set.
- **Citation accuracy:** at least 95% of cited passages genuinely support the associated answer.
- **Abstention quality:** at least 90% of unanswerable questions should be refused or escalated rather than guessed.
- Track retrieval Recall@5 as a diagnostic (target at least 90% of gold evidence passages appear in the top five results).
These are proposed acceptance targets, not measured results. Legal/contract owners should approve the test set and thresholds before launch.

### Estimated build time
Approximately **5–7 working days** for a prototype:
- Day 1: PDF extraction, page/section parsing, data checks.
- Days 2–3: chunking, embeddings, vector index, retrieval.
- Day 4: grounded answer generation and citation formatting.
- Day 5: evaluation set, error analysis, prompt/retrieval tuning.
- Days 6–7: access control, user testing, documentation and demo.
Production deployment, security review, and integration with document-management systems may require additional time.

### Key trade-offs
- **RAG vs fine-tuning:** RAG is faster to build and easier to update when a contract changes; fine-tuning does not reliably store a document's current facts.
- **Chunk size:** smaller chunks improve pinpoint retrieval but can lose context; larger chunks preserve context but may add irrelevant text and cost.
- **Hybrid retrieval:** keyword plus vector search improves exact clause-number and semantic matching, but adds implementation complexity.
- **Grounding vs fluency:** strict evidence-only answers may abstain more often, but reduce unsupported claims.
- **Cost and latency:** embedding once and retrieving a few passages per query is generally cheaper than sending the entire 60-page contract on every question.

### Why not just ask ChatGPT?
A general chat prompt may not reliably use the correct contract version, cite exact pages, enforce employee permissions, or consistently abstain when the answer is absent. A purpose-built RAG workflow indexes the approved document, retrieves traceable evidence, returns citations, supports repeatable evaluation, and can be governed with access controls. ChatGPT can still be useful as the language model inside the workflow, but the retrieval, grounding, evaluation, and controls make the solution dependable for this specific business task.

## C. Three-minute presentation outline
1. **Problem (30 sec):** A 60-page contract is hard to search; unsupported answers create legal and operational risk.
2. **Solution (60 sec):** Explain extraction → chunking → embeddings → retrieval → evidence-grounded answer with page citations.
3. **Trust (45 sec):** Show the 90% correctness, 95% citation accuracy, and abstention targets; explain human Legal escalation.
4. **Delivery (30 sec):** Prototype in 5–7 working days, subject to document quality and access requirements.
5. **Why not ChatGPT? (15 sec):** A generic chat lacks the controlled document retrieval, citations, permissions, and measurable evaluation required here.
