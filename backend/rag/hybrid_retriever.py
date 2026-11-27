import re
import sys
from pathlib import Path

from rank_bm25 import BM25Okapi

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.rag.embeddings import generate_embeddings
from backend.rag.vector_store import get_collection, get_document_chunks


def tokenize(text: str):
    return re.findall(r"\b\w+\b", text.lower())

def reciprocal_rank_fusion(
    ranked_lists: list[list[dict]],
    k: int = 60
):
    scores = {}
    records = {}

    for ranked_list in ranked_lists:
        for rank, item in enumerate(ranked_list, start=1):
            item_id = item["id"]

            scores[item_id] = (
                scores.get(item_id, 0)
                + 1 / (k + rank)
            )

            records[item_id] = item

    ordered_ids = sorted(
        scores,
        key=lambda item_id: scores[item_id],
        reverse=True
    )

    output = []

    for item_id in ordered_ids:
        item = records[item_id].copy()
        item["rrf_score"] = scores[item_id]
        output.append(item)

    return output

def hybrid_search(
    question: str,
    source_name: str | None = None,
    top_k: int = 10
):
    collection = get_collection()

    if collection.count() == 0:
        return []

    # 1. Vector search
    query_embedding = generate_embeddings([question])[0]

    vector_args = {
        "query_embeddings": [query_embedding],
        "n_results": min(top_k, collection.count())
    }

    if source_name:
        vector_args["where"] = {"source": source_name}

    vector_result = collection.query(
        **vector_args,
        include=["documents", "metadatas", "distances"]
    )

    vector_ranked = []

    ids = (vector_result.get("ids") or [[]])[0]
    documents = (vector_result.get("documents") or [[]])[0]
    metadatas = (vector_result.get("metadatas") or [[]])[0]
    distances = (vector_result.get("distances") or [[]])[0]

    for item_id, text, metadata, distance in zip(
        ids,
        documents,
        metadatas,
        distances
    ):
        vector_ranked.append({
            "id": item_id,
            "text": text,
            "metadata": metadata,
            "vector_distance": distance
        })

    # 2. BM25 keyword search
    documents = get_document_chunks(
        source_name=source_name
    )

    if not documents:
        return []

    tokenized_documents = [
        tokenize(item["text"])
        for item in documents
    ]

    bm25 = BM25Okapi(tokenized_documents)

    query_tokens = tokenize(question)
    bm25_scores = bm25.get_scores(query_tokens)

    bm25_ranked_indices = sorted(
        range(len(documents)),
        key=lambda i: bm25_scores[i],
        reverse=True
    )[:top_k]

    keyword_ranked = []

    for index in bm25_ranked_indices:
        item = documents[index]

        keyword_ranked.append({
            "id": item["id"],
            "text": item["text"],
            "metadata": item["metadata"],
            "bm25_score": float(bm25_scores[index])
        })

    # 3. Combine rankings using RRF
    return reciprocal_rank_fusion(
        [vector_ranked, keyword_ranked]
    )[:top_k]