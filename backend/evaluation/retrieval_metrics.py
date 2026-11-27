def precision_at_k(
    retrieved_ids: list[str],
    relevant_ids: set[str],
    k: int
):
    if k <= 0:
        raise ValueError("k must be positive")

    top_results = retrieved_ids[:k]

    if not top_results:
        return 0.0

    hits = sum(
        item_id in relevant_ids
        for item_id in top_results
    )

    return hits / len(top_results)

def recall_at_k(
    retrieved_ids: list[str],
    relevant_ids: set[str],
    k: int
):
    if not relevant_ids:
        return 0.0

    top_results = retrieved_ids[:k]

    hits = sum(
        item_id in relevant_ids
        for item_id in top_results
    )

    return hits / len(relevant_ids)

def reciprocal_rank(
    retrieved_ids: list[str],
    relevant_ids: set[str]
):
    for rank, item_id in enumerate(retrieved_ids, start=1):
        if item_id in relevant_ids:
            return 1 / rank

    return 0.0

def mean_reciprocal_rank(results: list[float]):
    if not results:
        return 0.0

    return sum(results) / len(results)