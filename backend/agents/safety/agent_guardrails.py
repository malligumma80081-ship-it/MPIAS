MAX_REQUEST_LENGTH = 3000
MAX_TASKS_PER_REQUEST = 4

SUPPORTED_TOOLS = {
    "ann_diabetes_prediction",
    "cnn_chest_xray_analysis",
    "clinical_text_analysis",
    "medical_evidence_search",
}


def validate_agent_request(request: str) -> None:
    if not request or not request.strip():
        raise ValueError("Request cannot be empty.")

    if len(request) > MAX_REQUEST_LENGTH:
        raise ValueError("Request is too long.")

    if "\x00" in request:
        raise ValueError("Invalid control character in request.")


def validate_plan(plan) -> None:
    if len(plan.tasks) > MAX_TASKS_PER_REQUEST:
        raise ValueError("Too many agent tasks.")

    for task in plan.tasks:
        if task.tool_name not in SUPPORTED_TOOLS:
            raise ValueError(
                f"Tool is not allowlisted: {task.tool_name}"
            )