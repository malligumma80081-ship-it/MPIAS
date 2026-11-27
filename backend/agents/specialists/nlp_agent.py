from typing import Any


async def run_nlp_agent(
    execute_tool,
    payload: dict[str, Any]
) -> dict[str, Any]:

    return await execute_tool(
        "clinical_text_analysis",
        payload
    )