"""FastAPI service:  uvicorn api:app --reload"""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

import rag

app = FastAPI(title="RAG API", description="Document Q&A using ChromaDB and Gemini")


class QueryRequest(BaseModel):
    query: str


@app.post("/query")
def query_rag(request: QueryRequest):
    try:
        return rag.answer(request.query)
    except Exception as exc:  # e.g. missing collection or API key
        raise HTTPException(status_code=500, detail=str(exc))
