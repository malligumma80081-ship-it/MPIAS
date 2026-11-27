
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class NLPRequest(BaseModel):

    model_config = ConfigDict(
        extra="forbid"
    )

    text: str = Field(
        min_length=1,
        max_length=20000,
    )

    use_transformer: bool = False


class NLPResponse(BaseModel):

    status: str

    sentences: list[str]

    tokens: list[dict[str, Any]]

    entities: list[dict[str, Any]]

    dosages: list[dict[str, Any]]

    frequencies: list[dict[str, Any]]

    measurements: list[dict[str, Any]]

    transformer_entities: list[dict[str, Any]]

    processing: dict[str, bool]

    disclaimer: str
