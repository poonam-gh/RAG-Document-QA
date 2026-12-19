"""Retrieval + answer generation, shared by the CLI and the API."""
import chromadb
from google import genai
from sentence_transformers import SentenceTransformer

import config

_model = None
_collection = None
_gemini = None


def _get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(config.EMBEDDING_MODEL)
    return _model


def _get_collection():
    global _collection
    if _collection is None:
        client = chromadb.PersistentClient(path=config.CHROMA_PATH)
        _collection = client.get_collection(name=config.COLLECTION_NAME)
    return _collection


def _get_gemini() -> genai.Client:
    global _gemini
    if _gemini is None:
        if not config.GEMINI_API_KEY:
            raise RuntimeError("GEMINI_API_KEY is not set. Copy .env.example to .env and add your key.")
        _gemini = genai.Client(api_key=config.GEMINI_API_KEY)
    return _gemini


def retrieve(query: str, top_k: int = config.TOP_K) -> list[dict]:
    """Return the top_k most similar chunks with their metadata."""
    embedding = _get_model().encode(query).tolist()
    results = _get_collection().query(query_embeddings=[embedding], n_results=top_k)
    return [
        {"text": doc, "metadata": meta}
        for doc, meta in zip(results["documents"][0], results["metadatas"][0])
    ]


def build_prompt(query: str, chunks: list[dict]) -> str:
    context = "\n\n".join(c["text"] for c in chunks)
    return f"""Answer the user's question using only the provided context.

Context:
{context}

Question:
{query}

Instructions:
- Give a clear, beginner-friendly answer.
- Use only information from the context.
- If the answer is not in the context, say: "I don't know based on the provided context."
"""


def answer(query: str) -> dict:
    chunks = retrieve(query)
    response = _get_gemini().models.generate_content(
        model=config.GEMINI_MODEL,
        contents=build_prompt(query, chunks),
    )
    return {"answer": response.text, "sources": chunks}
