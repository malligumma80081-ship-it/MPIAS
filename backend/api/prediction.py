
import logging

from fastapi import APIRouter, HTTPException, status

from backend.schemas.prediction import (
    PredictionRequest,
    PredictionResponse,
)
from backend.services.ann_service import (
    predict_diabetes_risk,
)

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api/v1/prediction",
    tags=["ANN Prediction"],
)

@router.post(
    "/ann",
    response_model=PredictionResponse,
)
async def ann_prediction(
    request: PredictionRequest,
):

    try:

        result = predict_diabetes_risk(
            request.model_dump()
        )

        return PredictionResponse(**result)

    except FileNotFoundError:

        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "ANN model artifacts are unavailable. "
                "Train the model before requesting predictions."
            ),
        )

    except Exception:

        logger.exception(
            "ANN prediction execution failed"
        )

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Prediction service encountered an error.",
        )