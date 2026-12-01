# Week 3 Assessment

Each assessment task is stored in its own separate folder.

## Folder structure

- `Task 1 - Data Audit and Model Evaluation/`
  - Python script, raw and cleaned CSV files, generated report and execution output.
- `Task 2 - Embeddings and Semantic Search/`
  - Python script containing the 12 FAQs, NumPy cosine similarity, keyword search and semantic search.
- `Task 3 - Tokens Cost Temperature and Hallucination/`
  - Python script and results/interpretation notes.
- `Task 4 - Decision Framework and Proposal/`
  - Decision framework table, one-page technical proposal and presentation outline.
- `requirements.txt`
  - Python dependencies for the tasks.

## Setup

Install dependencies from this folder:

```bash
pip install -r requirements.txt
```

Run each task's Python file from its own folder. Task 2 downloads the sentence-transformer model on first run. Task 3's live API experiments require `OPENAI_API_KEY`; enter the trainer's actual input/output prices using the environment variables documented in the Task 3 script.
