
import io
import logging

from fastapi import (
    APIRouter,
    File,
    HTTPException,
    UploadFile,
)
from PIL import Image, UnidentifiedImageError

from backend.schemas.image_prediction import (
    ImagePredictionResponse,
)
from backend.services.cnn_service import (
    predict_image,
)

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api/v1/image",
    tags=["CNN Image Analysis"],
)

MAX_IMAGE_SIZE = 10 * 1024 * 1024

ALLOWED_TYPES = {
    "image/jpeg",
    "image/png",
}

@router.post(
    "/analyze",
    response_model=ImagePredictionResponse,
)
async def analyze_image(
    file: UploadFile = File(...),  # noqa: B008
):

    if file.content_type not in ALLOWED_TYPES:

        raise HTTPException(
            status_code=415,
            detail="Only JPEG and PNG images are accepted.",
        )

    content = await file.read(
        MAX_IMAGE_SIZE + 1
    )

    if len(content) > MAX_IMAGE_SIZE:

        raise HTTPException(
            status_code=413,
            detail="Image exceeds the 10 MB limit.",
        )

    if not content:

        raise HTTPException(
            status_code=400,
            detail="Uploaded image is empty.",
        )

    try:

        with Image.open(
            io.BytesIO(content)
        ) as image:

            image.verify()

        with Image.open(
            io.BytesIO(content)
        ) as image:

            result = predict_image(
                image.copy()
            )

        return ImagePredictionResponse(**result)

    except UnidentifiedImageError:

        raise HTTPException(
            status_code=400,
            detail="Invalid image file.",
        )

    except FileNotFoundError:

        raise HTTPException(
            status_code=503,
            detail="CNN model is not trained or available.",
        )

    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error),
        )

    except Exception:

        logger.exception(
            "Image analysis failed"
        )

        raise HTTPException(
            status_code=500,
            detail="Image processing failed.",
        )

    finally:

        await file.close()