import sys
from pathlib import Path

from backend.agents.planner import create_plan
from backend.agents.safety.agent_guardrails import (
    validate_agent_request,
    validate_plan,
)
from backend.agents.schemas import (
    AgentResult,
    OrchestrationResult,
)
from backend.agents.specialists.ann_agent import run_ann_agent
from backend.agents.specialists.cnn_agent import run_cnn_agent
from backend.agents.specialists.nlp_agent import run_nlp_agent
from backend.agents.specialists.rag_agent import run_rag_agent
from backend.agents.state.memory import AgentMemory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SPECIALISTS = {
    "ann": run_ann_agent,
    "cnn": run_cnn_agent,
    "nlp": run_nlp_agent,
    "rag": run_rag_agent,
}


class MPIASOrchestrator:

    def __init__(self, execute_tool):
        self.execute_tool = execute_tool
        self.memory = AgentMemory()

    async def run(
        self,
        request: str,
        payloads: dict | None = None
    ) -> OrchestrationResult:

        validate_agent_request(request)

        plan = create_plan(request)
        validate_plan(plan)

        if not plan.tasks:
            return OrchestrationResult(
                request_id=plan.request_id,
                status="blocked",
                plan=plan,
                results=[],
                human_review_required=True,
                summary=(
                    "No supported task was identified. "
                    "Please provide a supported research request."
                )
            )

        payloads = payloads or {}
        results: list[AgentResult] = []

        for task in plan.tasks:
            specialist = SPECIALISTS[task.agent]

            try:
                # Each specialist receives only its own supplied payload.
                agent_payload = payloads.get(task.agent, {})

                output = await specialist(
                    self.execute_tool,
                    agent_payload
                )

                result = AgentResult(
                    agent=task.agent,
                    status="success",
                    output=output
                )

            except (RuntimeError, ValueError, TypeError, KeyError):
                # Avoid returning internal stack traces to the caller.
                result = AgentResult(
                    agent=task.agent,
                    status="failed",
                    error="Agent execution failed. Check server logs."
                )

            results.append(result)

            self.memory.add_result(
                plan.request_id,
                result.model_dump()
            )

        successful = sum(
            result.status == "success" for result in results
        )

        if successful == len(results):
            status = "completed"
        elif successful > 0:
            status = "partial"
        else:
            status = "failed"

        summary = (
            f"Executed {len(results)} specialist task(s); "
            f"{successful} succeeded. Human review is required."
        )

        return OrchestrationResult(
            request_id=plan.request_id,
            status=status,
            plan=plan,
            results=results,
            human_review_required=True,
            summary=summary
        )