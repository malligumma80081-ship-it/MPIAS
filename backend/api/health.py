
import logging

from fastapi import APIRouter

from backend.config import settings
from backend.schemas.health import (
    HealthResponse,
    create_health_response,
)

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api/v1",
    tags=["System Health"],
)

@router.get(
    "/health",
    response_model=HealthResponse,
)
async def health_check() -> HealthResponse:

    logger.info("Health check requested")

    return create_health_response(
        app_name=settings.app_name,
        version=settings.app_version,
        environment=settings.environment,
    )

@router.get("/")

async def root():

    return {
        "message": (
            "Medical Prediction & Image Analysis System API"
        ),
        "status": "running",
        "documentation": "/docs",
    }