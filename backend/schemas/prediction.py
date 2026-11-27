
from pydantic import BaseModel, ConfigDict, Field


class PredictionRequest(BaseModel):

    model_config = ConfigDict(
        extra="forbid"
    )

    pregnancies: int = Field(ge=0, le=30)

    glucose: float = Field(ge=0, le=500)

    blood_pressure: float = Field(ge=0, le=300)

    skin_thickness: float = Field(ge=0, le=150)

    insulin: float = Field(ge=0, le=2000)

    bmi: float = Field(ge=0, le=150)

    diabetes_pedigree_function: float = Field(
        ge=0,
        le=10,
    )

    age: int = Field(ge=1, le=120)

class PredictionResponse(BaseModel):

    model_name: str

    model_version: str

    predicted_class: int

    model_score: float

    threshold: float

    disclaimer: str