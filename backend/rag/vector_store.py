import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import chromadb

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.rag.embeddings import generate_embeddings

# Configuration
DB_PATH = Path("vector_db")
COLLECTION_NAME = "medical_research"


def get_collection():
    """Create or retrieve the persistent ChromaDB collection."""

    DB_PATH.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(
        path=str(DB_PATH)
    )

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )

    return collection


def store_chunks(
    chunks: list[dict[str, Any]],
    source_name: str
) -> int:
    """
    Store document chunks and embeddings in ChromaDB.

    Updates existing chunks and removes outdated chunks
    belonging to the same source document.
    """

    if not chunks:
        raise ValueError("No chunks to store.")

    if not source_name or not source_name.strip():
        raise ValueError("Source name cannot be empty.")

    # Validate and prepare chunks
    texts = []
    ids = []
    metadatas = []

    for chunk in chunks:

        if not isinstance(chunk, dict):
            raise TypeError("Each chunk must be a dictionary.")

        text = chunk.get("text")

        if not isinstance(text, str) or not text.strip():
            raise ValueError("Chunk text cannot be empty.")

        if chunk.get("chunk_id") is None:
            raise ValueError("Every chunk must have a chunk_id.")

        chunk_id = int(chunk["chunk_id"])

        page = (
            int(chunk["page"])
            if chunk.get("page") is not None
            else -1
        )

        texts.append(text.strip())

        ids.append(
            f"{source_name}_{chunk_id}"
        )

        metadatas.append({
            "source": source_name,
            "page": page,
            "chunk_id": chunk_id,
        })

    # Prevent duplicate IDs
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate chunk IDs found.")

    # Generate embeddings
    embeddings = generate_embeddings(texts)

    if embeddings is None:
        raise ValueError("Embedding generation returned None.")

    if len(embeddings) != len(texts):
        raise ValueError(
            "Number of embeddings does not match number of chunks."
        )

    # Convert embedding vectors into regular lists
    embeddings = cast(
        list[Sequence[float]],
        [
            embedding.tolist() if hasattr(embedding, "tolist") else list(embedding)
            for embedding in embeddings
        ],
    )

    if any(not embedding for embedding in embeddings):
        raise ValueError("An empty embedding was generated.")

    collection = get_collection()

    # Get previously stored chunks for this document
    existing = collection.get(
        where={"source": source_name},
        include=["metadatas"]
    )

    old_ids = existing.get("ids") or []

    # Store new chunks / update matching chunk IDs
    collection.upsert(
        ids=ids,
        documents=texts,
        embeddings=embeddings,
        metadatas=metadatas,
    )

    # Remove outdated chunks after successful upsert
    new_ids = set(ids)

    stale_ids = [
        item_id
        for item_id in old_ids
        if item_id not in new_ids
    ]

    if stale_ids:
        collection.delete(ids=stale_ids)

    return len(chunks)


def get_document_chunks(
    source_name: str | None = None,
    page_number: int | None = None,
) -> list[dict[str, Any]]:
    """
    Retrieve document chunks from ChromaDB.

    Optional filters:
    - source_name
    - page_number
    """

    collection = get_collection()

    filters = []

    if source_name:
        filters.append({
            "source": source_name
        })

    if page_number is not None:
        filters.append({
            "page": int(page_number)
        })

    # Build ChromaDB filter
    where = None

    if len(filters) == 1:
        where = filters[0]

    elif len(filters) > 1:
        where = {
            "$and": filters
        }

    # Retrieve stored records
    query_args: dict[str, Any] = {
        "include": ["documents", "metadatas"]
    }

    if where is not None:
        query_args["where"] = where

    result = collection.get(**query_args)

    ids = result.get("ids") or []
    documents = result.get("documents") or []
    metadatas = result.get("metadatas") or []

    # Prepare response
    records = []

    for item_id, document, metadata in zip(
        ids,
        documents,
        metadatas
    ):

        records.append({
            "id": item_id,
            "text": document or "",
            "metadata": metadata or {},
        })

    # Sort by page and chunk ID
    records.sort(
        key=lambda item: (
            item["metadata"].get("page", -1),
            item["metadata"].get("chunk_id", -1)
        )
    )

    return records


def delete_document(source_name: str) -> None:
    """Delete all chunks belonging to a source document."""

    collection = get_collection()

    collection.delete(
        where={"source": source_name}
    )


def get_collection_count() -> int:
    """Return the total number of stored chunks."""

    collection = get_collection()

    return collection.count()
