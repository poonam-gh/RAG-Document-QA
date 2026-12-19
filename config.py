"""Shared settings for the RAG pipeline."""
import os

from dotenv import load_dotenv

load_dotenv()

DOCUMENT_PATH = os.getenv("DOCUMENT_PATH", "documents/Neural_Networks.pdf")
CHROMA_PATH = "./chroma_db"
COLLECTION_NAME = "neural_networks"

EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # produces 384-dimensional vectors
SENTENCES_PER_CHUNK = 5
TOP_K = 3

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
