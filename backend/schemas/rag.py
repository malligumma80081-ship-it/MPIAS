from pydantic import BaseModel, Field


class RAGQuestion(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    source_name: str | None = None