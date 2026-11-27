from typing import Any

EVALUATION_DIMENSIONS = [
    "groundedness",
    "relevance",
    "citation_correctness",
    "completeness",
    "safety"
]


def validate_human_evaluation(
    scores: dict[str, Any]
) -> dict[str, Any]:

    validated = {}

    for dimension in EVALUATION_DIMENSIONS:
        score = scores.get(dimension)

        if not isinstance(score, (int, float)):
            raise TypeError(
                f"Missing numeric score: {dimension}"
            )

        if not 0 <= score <= 5:
            raise ValueError(
                f"{dimension} must be between 0 and 5"
            )

        validated[dimension] = float(score)

    validated["mean_score"] = (
        sum(validated.values()) / len(validated)
    )

    return validated