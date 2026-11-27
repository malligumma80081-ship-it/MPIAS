from pathlib import Path
from uuid import uuid4

import chromadb

from backend.rag.chunking import create_chunks
from backend.rag.embeddings import generate_embeddings

VECTOR_DB_PATH = Path("vector_db")
COLLECTION_NAME = "clinician_review_references"


def _collection():
    VECTOR_DB_PATH.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(VECTOR_DB_PATH))
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def index_reference(
    title: str,
    pages: list[dict],
    reference_id: str | None = None,
) -> dict[str, int | str]:
    if not title.strip():
        raise ValueError("Reference title cannot be empty.")

    chunks = create_chunks(pages)
    if not chunks:
        raise ValueError("The PDF contains no extractable reference text.")

    reference_id = reference_id or uuid4().hex
    embeddings = generate_embeddings([chunk["text"] for chunk in chunks])
    collection = _collection()
    existing = collection.get(
        where={"reference_id": reference_id},
        include=["metadatas"],
    )
    existing_ids = set(existing.get("ids") or [])
    indexed_ids = [
        f"{reference_id}_{chunk['chunk_id']}" for chunk in chunks
    ]
    collection.upsert(
        ids=list(indexed_ids),
        documents=[chunk["text"] for chunk in chunks],
        embeddings=embeddings,
        metadatas=[
            {
                "reference_id": reference_id,
                "title": title.strip()[:120],
                "page": int(chunk["page"]),
                "chunk_id": int(chunk["chunk_id"]),
            }
            for chunk in chunks
        ],
    )
    obsolete_ids = existing_ids - set(indexed_ids)
    if obsolete_ids:
        collection.delete(ids=sorted(obsolete_ids))
    return {
        "reference_id": reference_id,
        "chunks_indexed": len(chunks),
    }


def delete_reference(reference_id: str) -> None:
    collection = _collection()
    existing = collection.get(
        where={"reference_id": reference_id},
        include=["metadatas"],
    )
    ids = existing.get("ids") or []
    if ids:
        collection.delete(ids=ids)


def search_references(question: str, top_k: int = 5) -> list[dict]:
    collection = _collection()
    count = collection.count()
    if count == 0:
        return []

    result = collection.query(
        query_embeddings=generate_embeddings([question]),
        n_results=min(top_k, count),
        include=["documents", "metadatas", "distances"],
    )
    ids = (result.get("ids") or [[]])[0]
    documents = (result.get("documents") or [[]])[0]
    metadatas = (result.get("metadatas") or [[]])[0]
    distances = (result.get("distances") or [[]])[0]
    return [
        {
            "id": item_id,
            "text": document or "",
            "metadata": metadata or {},
            "distance": float(distance),
        }
        for item_id, document, metadata, distance in zip(
            ids,
            documents,
            metadatas,
            distances,
        )
    ]
