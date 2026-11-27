from functools import lru_cache

from sentence_transformers import CrossEncoder

MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

@lru_cache(maxsize=1)
def get_reranker():
    return CrossEncoder(MODEL_NAME)

def rerank_evidence(
    question: str,
    candidates: list[dict],
    top_k: int = 4
):
    if not candidates:
        return []

    model = get_reranker()

    pairs = [
        [question, item["text"]]
        for item in candidates
    ]

    scores = model.predict(pairs)

    ranked = []

    for item, score in zip(candidates, scores):
        result = item.copy()
        result["rerank_score"] = float(score)
        ranked.append(result)

    ranked.sort(
        key=lambda item: item["rerank_score"],
        reverse=True
    )

    return ranked[:top_k]