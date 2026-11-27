import sys
from pathlib import Path

from backend.agents.planner import create_plan

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

def test_cnn_and_rag_plan():
    plan = create_plan(
        "Analyze a chest X-ray image and retrieve research evidence."
    )

    agents = [task.agent for task in plan.tasks]

    assert "cnn" in agents
    assert "rag" in agents


def test_nlp_plan():
    plan = create_plan(
        "Extract entities from a clinical note."
    )

    agents = [task.agent for task in plan.tasks]

    assert agents == ["nlp"]


def test_unsupported_request():
    plan = create_plan("Tell me a joke.")

    assert plan.tasks == []