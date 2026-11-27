def precision_at_k(
    retrieved_ids: list[str],
    relevant_ids: set[str],
    k: int
) -> float:

    if k <= 0:
        raise ValueError("k must be greater than zero.")

    selected = retrieved_ids[:k]

    if not selected:
        return 0.0

    relevant_count = sum(
        item in relevant_ids for item in selected
    )

    return relevant_count / len(selected)


def recall_at_k(
    retrieved_ids: list[str],
    relevant_ids: set[str],
    k: int
) -> float:

    if k <= 0:
        raise ValueError("k must be greater than zero.")

    if not relevant_ids:
        return 0.0

    selected = retrieved_ids[:k]

    relevant_count = sum(
        item in relevant_ids for item in selected
    )

    return relevant_count / len(relevant_ids)


def reciprocal_rank(
    retrieved_ids: list[str],
    relevant_ids: set[str]
) -> float:

    for rank, item in enumerate(retrieved_ids, start=1):
        if item in relevant_ids:
            return 1.0 / rank

    return 0.0