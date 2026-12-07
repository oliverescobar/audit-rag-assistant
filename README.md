# 📘 Audit Standards RAG Assistant

A question-answering app over PCAOB auditing standards. It retrieves the relevant passages, reranks them, and has an LLM answer **only from those passages, with a citation to the standard and page**. When the standards don't cover a question, it says so instead of guessing.

![Answer with cited sources](docs/screenshot_answer.png)

## How it works

1. **Ingest:** PCAOB standards (AS 1215, AS 2401, AS 2415) are loaded from PDF, cleaned of website menus and footers, and split into 1,000-character chunks with 150-character overlap.
2. **Retrieve:** the question is embedded with `BAAI/bge-small-en-v1.5`, and the 20 most similar chunks are pulled from a Chroma vector database.
3. **Rerank:** a cross-encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`) scores each chunk against the question and keeps the best 4.
4. **Generate:** Claude answers using only those 4 chunks, citing each claim as `[standard, page]`, and replies "I don't know" when the sources don't contain the answer.
5. **Safety check:** if the best reranker score is low, the app shows a low-confidence warning.

## Evaluation

A 19-question test set, with the correct page for each answer verified against the source text:

| Method | Standard@1 | Page hit@4 | MRR |
|---|---|---|---|
| Vector search only | 100% | 89% | 0.75 |
| Vector search + cross-encoder reranking | 100% | **100%** | **1.00** |

**Key finding:** a document-level metric (Standard@1) reported 100% for both methods. Only page-level metrics revealed that vector search often found the right standard but the wrong section. See [`experiments.md`](experiments.md) for the full experiment log, including approaches that didn't help.

## Refusing out-of-scope questions

![Low-confidence warning and refusal](docs/screenshot_refusal.png)

## Tech stack

Python · LangChain · Chroma · sentence-transformers · Claude (Anthropic API) · Streamlit · pypdf

## Run it yourself

```powershell
git clone https://github.com/oliverescobar/audit-rag-assistant.git
cd audit-rag-assistant
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

1. Create a `.env` file containing `ANTHROPIC_API_KEY=your-key`.
2. Save PCAOB standards as PDFs into `data/` (named like `AS1215_Audit_Documentation.pdf`).
3. Build the database: `python ingest.py`
4. Start the app: `streamlit run app.py`
5. Optional: measure retrieval with `python evaluate.py`

## Limitations and next steps

- **Lists that cross a page break** are split into separate chunks, so the second half can be missed. Fix: chunk across pages while tracking page numbers.
- **The evaluation set has saturated at 100%.** Next: harder questions with vaguer wording, cross-standard questions, and borderline out-of-scope questions.
- **The low-confidence threshold** has been checked on only a few questions and needs tuning on more.
- Covers 3 standards so far; the pipeline is built to scale to the full set.