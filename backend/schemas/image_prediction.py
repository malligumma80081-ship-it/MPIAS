
from pydantic import BaseModel


class ImagePredictionResponse(BaseModel):

    model_name: str

    model_version: str

    predicted_class: str

    class_scores: dict[str, float]

    disclaimer: str