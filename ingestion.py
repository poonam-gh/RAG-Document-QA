"""Extract text from a PDF, chunk it, embed it and store it in ChromaDB."""
import chromadb
import pymupdf
from sentence_transformers import SentenceTransformer

import config


def extract_text(pdf_path: str) -> str:
    with pymupdf.open(pdf_path) as document:
        return "".join(page.get_text() for page in document)


def create_chunks(text: str, sentences_per_chunk: int = config.SENTENCES_PER_CHUNK) -> list[str]:
    """Group the text into chunks of N sentences."""
    sentences = [s.strip() for s in text.split(".") if s.strip()]
    return [
        ". ".join(sentences[i : i + sentences_per_chunk]) + "."
        for i in range(0, len(sentences), sentences_per_chunk)
    ]


def main() -> None:
    chunks = create_chunks(extract_text(config.DOCUMENT_PATH))
    print("Number of chunks:", len(chunks))

    model = SentenceTransformer(config.EMBEDDING_MODEL)
    embeddings = model.encode(chunks)
    print("Embedding shape:", embeddings.shape)  # (num_chunks, 384)

    client = chromadb.PersistentClient(path=config.CHROMA_PATH)
    collection = client.get_or_create_collection(name=config.COLLECTION_NAME)

    source = config.DOCUMENT_PATH.split("/")[-1]
    # upsert, so re-running ingestion does not fail on duplicate IDs
    collection.upsert(
        ids=[f"chunk_{i}" for i in range(len(chunks))],
        documents=chunks,
        embeddings=embeddings.tolist(),
        metadatas=[{"source": source, "chunk_index": i} for i in range(len(chunks))],
    )
    print("Documents stored:", collection.count())


if __name__ == "__main__":
    main()
