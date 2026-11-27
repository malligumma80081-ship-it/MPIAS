import sys
from pathlib import Path
from uuid import uuid4

from backend.agents.schemas import AgentPlan, AgentTask

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

AGENT_TO_TOOL = {
    "ann": "ann_diabetes_prediction",
    "cnn": "cnn_chest_xray_analysis",
    "nlp": "clinical_text_analysis",
    "rag": "medical_evidence_search",
}


def create_plan(request: str) -> AgentPlan:
    """
    Create a conservative, rule-based execution plan.

    This is the first version of the planner.
    Do not let an LLM freely select arbitrary tools.
    """

    text = request.lower()
    tasks: list[AgentTask] = []

    if any(word in text for word in [
        "diabetes", "glucose", "blood pressure",
        "tabular", "ann prediction"
    ]):
        tasks.append(
            AgentTask(
                agent="ann",
                tool_name=AGENT_TO_TOOL["ann"],
                reason="The request appears to involve tabular data analysis."
            )
        )

    if any(word in text for word in [
        "x-ray", "xray", "chest image",
        "chest scan", "image analysis", "cnn"
    ]):
        tasks.append(
            AgentTask(
                agent="cnn",
                tool_name=AGENT_TO_TOOL["cnn"],
                reason="The request appears to involve medical image analysis."
            )
        )

    if any(word in text for word in [
        "clinical note", "medical note", "extract entities",
        "symptoms", "dosage", "nlp", "clinical text"
    ]):
        tasks.append(
            AgentTask(
                agent="nlp",
                tool_name=AGENT_TO_TOOL["nlp"],
                reason="The request appears to involve clinical text processing."
            )
        )

    if any(word in text for word in [
        "evidence", "research", "literature",
        "papers", "references", "rag", "summarize"
    ]):
        tasks.append(
            AgentTask(
                agent="rag",
                tool_name=AGENT_TO_TOOL["rag"],
                reason="The request appears to require evidence retrieval."
            )
        )

    return AgentPlan(
        request_id=str(uuid4()),
        tasks=tasks,
        requires_human_review=True
    )