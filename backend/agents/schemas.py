from typing import Any, Literal

from pydantic import BaseModel, Field

AgentName = Literal["ann", "cnn", "nlp", "rag"]


class AgentTask(BaseModel):
    agent: AgentName
    tool_name: str
    reason: str


class AgentPlan(BaseModel):
    request_id: str
    tasks: list[AgentTask] = Field(default_factory=list)
    requires_human_review: bool = True


class AgentResult(BaseModel):
    agent: str
    status: Literal["success", "failed", "skipped"]
    output: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None


class OrchestrationResult(BaseModel):
    request_id: str
    status: Literal["completed", "partial", "blocked", "failed"]
    plan: AgentPlan
    results: list[AgentResult]
    human_review_required: bool = True
    summary: str