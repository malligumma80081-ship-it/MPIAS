
import logging
import sys
from pathlib import Path

from fastapi import (
    APIRouter,
    HTTPException,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.schemas.nlp import (
    NLPRequest,
    NLPResponse,
)
from backend.services.nlp_service import (
    analyze_clinical_text,
)

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api/v1/nlp",
    tags=["Clinical NLP"],
)


@router.post(
    "/analyze",
    response_model=NLPResponse,
)
def analyze_text(
    request: NLPRequest,
):

    try:

        result = analyze_clinical_text(
            text=request.text,
            use_transformer=request.use_transformer,
        )

        return NLPResponse(**result)

    except ValueError as error:

        raise HTTPException(
            status_code=422,
            detail=str(error),
        )

    except Exception:

        logger.exception(
            "Clinical NLP processing failed"
        )

        raise HTTPException(
            status_code=500,
            detail="Clinical NLP processing failed.",
        )
