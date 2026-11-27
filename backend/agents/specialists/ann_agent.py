from typing import Any


async def run_ann_agent(
    execute_tool,
    payload: dict[str, Any]
) -> dict[str, Any]:

    return await execute_tool(
        "ann_diabetes_prediction",
        payload
    )