from typing import Any


async def run_cnn_agent(
    execute_tool,
    payload: dict[str, Any]
) -> dict[str, Any]:

    return await execute_tool(
        "cnn_chest_xray_analysis",
        payload
    )