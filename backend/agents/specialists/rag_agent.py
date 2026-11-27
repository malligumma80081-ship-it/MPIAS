from typing import Any


async def run_rag_agent(
    execute_tool,
    payload: dict[str, Any]
) -> dict[str, Any]:

    return await execute_tool(
        "medical_evidence_search",
        payload
    )