import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.evaluation.retrieval_metrics import (
    mean_reciprocal_rank,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from backend.rag.hybrid_retriever import hybrid_search
from backend.rag.reranker import rerank_evidence

DATASET_PATH = Path(
    "backend/evaluation/test_questions.json"
)

def evaluate():
    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        dataset = json.load(file)

    precision_values = []
    recall_values = []
    reciprocal_values = []

    for test_case in dataset:
        relevant_ids = set(
            test_case["relevant_chunk_ids"]
        )

        if not relevant_ids:
            print(
                "Skipping unannotated question:",
                test_case["question"]
            )
            continue

        candidates = hybrid_search(
            question=test_case["question"],
            source_name=test_case.get("source_name"),
            top_k=10
        )

        reranked = rerank_evidence(
            question=test_case["question"],
            candidates=candidates,
            top_k=4
        )

        retrieved_ids = [
            item["id"]
            for item in reranked
        ]

        p = precision_at_k(
            retrieved_ids,
            relevant_ids,
            4
        )

        r = recall_at_k(
            retrieved_ids,
            relevant_ids,
            4
        )

        rr = reciprocal_rank(
            retrieved_ids,
            relevant_ids
        )

        precision_values.append(p)
        recall_values.append(r)
        reciprocal_values.append(rr)

        print("\nQuestion:", test_case["question"])
        print("Precision@4:", round(p, 3))
        print("Recall@4:", round(r, 3))
        print("Reciprocal rank:", round(rr, 3))

    if not precision_values:
        print("No annotated questions available.")
        return

    print("\n--- FINAL RAG RETRIEVAL REPORT ---")

    print(
        "Mean Precision@4:",
        round(sum(precision_values) / len(precision_values), 3)
    )

    print(
        "Mean Recall@4:",
        round(sum(recall_values) / len(recall_values), 3)
    )

    print(
        "MRR:",
        round(mean_reciprocal_rank(reciprocal_values), 3)
    )

if __name__ == "__main__":
    evaluate()