from backend.rag.embeddings import generate_embeddings
from backend.rag.vector_store import get_collection


def retrieve_evidence(
    question: str,
    top_k: int = 4,
    source_name: str | None = None
):
    if not question.strip():
        raise ValueError("Question cannot be empty.")

    if not 1 <= top_k <= 10:
        raise ValueError("top_k must be between 1 and 10.")

    collection = get_collection()

    if collection.count() == 0:
        return []

    query_embedding = generate_embeddings([question])[0]

    query_args = {
        "query_embeddings": [query_embedding],
        "n_results": min(top_k, collection.count())
    }

    if source_name:
        query_args["where"] = {"source": source_name}

    results = collection.query(**query_args)

    documents = (results.get("documents") or [[]])[0]
    metadatas = (results.get("metadatas") or [[]])[0]
    distances = (results.get("distances") or [[]])[0]

    evidence = []

    for document, metadata, distance in zip(documents, metadatas, distances):
        evidence.append({
            "text": document,
            "source": metadata["source"],
            "page": metadata["page"],
            "chunk_id": metadata["chunk_id"],
            "distance": distance
        })

    return evidence