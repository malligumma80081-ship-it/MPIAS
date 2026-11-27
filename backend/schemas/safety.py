from pydantic import BaseModel, Field


class ReviewRequest(BaseModel):
    status: str
    reviewer: str = Field(min_length=2, max_length=100)
    comments: str = Field(default="", max_length=2000)