import sys
from pathlib import Path

import pytest

from backend.agents.orchestrator import MPIASOrchestrator

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
@pytest.mark.asyncio
async def test_orchestrator_calls_nlp_tool():

    calls = []

    async def fake_executor(tool_name, payload):
        calls.append(tool_name)

        return {
            "message": "Synthetic NLP result",
            "entities": []
        }

    orchestrator = MPIASOrchestrator(fake_executor)

    result = await orchestrator.run(
        "Extract entities from a clinical note.",
        payloads={
            "nlp": {
                "clinical_text": "Synthetic clinical note."
            }
        }
    )

    assert result.status == "completed"
    assert calls == ["clinical_text_analysis"]
    assert result.human_review_required is True

@pytest.mark.asyncio
async def test_orchestrator_handles_tool_failure():

    async def failing_executor(tool_name, payload):
        raise RuntimeError("Synthetic tool failure")

    orchestrator = MPIASOrchestrator(failing_executor)

    result = await orchestrator.run(
        "Extract entities from a clinical note."
    )

    assert result.status == "failed"
    assert result.results[0].status == "failed"
    assert result.human_review_required is True