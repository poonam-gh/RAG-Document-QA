# RAG Practice: Document Question Answering

A retrieval-augmented generation (RAG) pipeline that answers questions from a PDF document, with every answer grounded in the document's own content.

**Tech stack:** Python, FastAPI, PyMuPDF, Sentence Transformers, ChromaDB, Gemini API

## What this project does

1. **Document question-answering workflow.** Extracts text from documents (PyMuPDF), splits the content into chunks, generates embeddings for each chunk and stores them in a ChromaDB vector collection.
2. **Semantic retrieval.** Uses the `all-MiniLM-L6-v2` embedding model to generate 384-dimensional vectors, then performs semantic similarity search to retrieve the most relevant document context for a question.
3. **Grounded answers with Gemini.** Passes the retrieved context and the question to the Gemini API, which generates an answer based only on the supplied document content. If the answer is not in the context, it says so instead of guessing.

## Pipeline

```
Indexing   PDF -> extract text -> chunk -> embed (384-dim) -> ChromaDB collection
Querying   question -> embed -> top-3 similar chunks -> prompt + context -> Gemini -> answer
```

## Project structure

| File | Purpose |
|------|---------|
| `config.py` | Settings: paths, model names, chunk size, top-k |
| `ingestion.py` | Extracts text, chunks it, embeds it and stores it in ChromaDB |
| `rag.py` | Retrieval and Gemini answer generation (shared logic) |
| `query.py` | Command-line interface |
| `api.py` | FastAPI service with a `POST /query` endpoint |

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env     # then add your own GEMINI_API_KEY
```

Place the PDF you want to query at `documents/Neural_Networks.pdf`, or set `DOCUMENT_PATH` in `.env`. PDFs and the `chroma_db/` folder are git-ignored.

## Usage

```bash
python ingestion.py                          # build the vector store
python query.py "What is backpropagation?"   # ask from the command line
uvicorn api:app --reload                     # or start the API
```

API request:

```bash
curl -X POST http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is gradient descent?"}'
```

The response contains the generated `answer` and the retrieved `sources` (chunk text and metadata). Interactive API docs are at http://127.0.0.1:8000/docs.

## Design notes

- **Chunking:** groups the text into chunks of 5 sentences each, so chunks end on sentence boundaries.
- **Same model for documents and questions:** both are embedded with `all-MiniLM-L6-v2` so they share one vector space.
- **Re-runnable ingestion:** chunks are stored with `upsert`, so running ingestion again does not fail on duplicate IDs.
- **Secrets:** the Gemini key is read from the environment (`.env`), never hardcoded.
