from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from backend.agents.planner import AGENT_TO_TOOL, create_plan
from backend.agents.safety.agent_guardrails import validate_agent_request, validate_plan

router = APIRouter(
    prefix="/api/v1/agents",
    tags=["MCP & Agentic AI"],
)


class AgentRunRequest(BaseModel):
    request: str = Field(min_length=1, max_length=3000)
    payloads: dict = Field(default_factory=dict)


@router.get("/tools")
def list_agent_tools():
    return {
        "tools": [
            {
                "agent": agent,
                "tool_name": tool_name,
                "description": {
                    "ann": "Tabular diabetes-risk research prediction (ANN).",
                    "cnn": "Chest X-ray research image analysis (CNN).",
                    "nlp": "Clinical text entity/dosage/frequency extraction (NLP).",
                    "rag": "Evidence-grounded medical research retrieval (RAG).",
                }.get(agent, ""),
            }
            for agent, tool_name in AGENT_TO_TOOL.items()
        ]
    }


@router.post("/plan")
def plan_agent_request(payload: AgentRunRequest):
    try:
        validate_agent_request(payload.request)
        plan = create_plan(payload.request)
        validate_plan(plan)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "request_id": plan.request_id,
        "requires_human_review": plan.requires_human_review,
        "tasks": [task.model_dump() for task in plan.tasks],
    }


@router.post("/run")
async def run_agent_request(payload: AgentRunRequest):
    try:
        validate_agent_request(payload.request)
        plan = create_plan(payload.request)
        validate_plan(plan)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if not plan.tasks:
        return {
            "request_id": plan.request_id,
            "status": "blocked",
            "summary": "No supported task was identified. Please provide a supported research request.",
            "results": [],
            "plan": [task.model_dump() for task in plan.tasks],
            "human_review_required": True,
        }

    try:
        from backend.agents.mcp_executor import MCPToolExecutor
        from backend.agents.orchestrator import MPIASOrchestrator

        executor = MCPToolExecutor()
        await executor.connect()
        try:
            orchestrator = MPIASOrchestrator(executor.execute)
            result = await orchestrator.run(payload.request, payloads=payload.payloads)
        finally:
            await executor.close()
    except Exception as exc:
        return {
            "request_id": plan.request_id,
            "status": "failed",
            "summary": "Agent orchestration could not be completed. Check MCP server configuration and logs.",
            "error": str(exc),
            "results": [],
            "plan": [task.model_dump() for task in plan.tasks],
            "human_review_required": True,
        }

    return {
        "request_id": result.request_id,
        "status": result.status,
        "summary": result.summary,
        "results": [r.model_dump() for r in result.results],
        "plan": [task.model_dump() for task in result.plan.tasks],
        "human_review_required": result.human_review_required,
    }
