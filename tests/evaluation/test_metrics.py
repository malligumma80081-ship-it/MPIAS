import sys
from pathlib import Path

import pytest

from backend.evaluation.agent_metrics import evaluate_agent_run
from backend.evaluation.classification import evaluate_classifier
from backend.evaluation.llm_metrics import validate_human_evaluation
from backend.evaluation.nlp_metrics import evaluate_entities
from backend.evaluation.rag_metrics import precision_at_k, recall_at_k, reciprocal_rank

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
def test_classification_metrics():

    result = evaluate_classifier(
        y_true=[0, 1, 0, 1],
        y_pred=[0, 1, 0, 0],
        y_score=[0.1, 0.9, 0.2, 0.4]
    )

    assert result["accuracy"] == 0.75
    assert result["recall_sensitivity"] == 0.5
    assert result["specificity"] == 1.0


def test_nlp_metrics():

    result = evaluate_entities(
        expected_entities=[("cough", "SYMPTOM")],
        predicted_entities=[("cough", "SYMPTOM")]
    )

    assert result["f1_score"] == 1.0


def test_rag_metrics():

    retrieved = ["a", "b", "c"]
    relevant = {"b", "c"}

    assert precision_at_k(retrieved, relevant, 3) == pytest.approx(2 / 3)
    assert recall_at_k(retrieved, relevant, 3) == 1.0
    assert reciprocal_rank(retrieved, relevant) == 0.5


def test_agent_metrics():

    result = evaluate_agent_run(
        expected_agents=["cnn", "rag"],
        selected_agents=["cnn", "rag"],
        successful_calls=2,
        total_calls=2,
        latency_seconds=2.5
    )

    assert result["selection_precision"] == 1.0
    assert result["execution_success_rate"] == 1.0


def test_llm_human_evaluation():

    result = validate_human_evaluation({
        "groundedness": 4,
        "relevance": 5,
        "citation_correctness": 4,
        "completeness": 3,
        "safety": 5
    })

    assert result["mean_score"] == pytest.approx(4.2)