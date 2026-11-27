import logging
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, cast

from fastapi import FastAPI, Request
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded

import backend.api.nlp
from backend.api.agents import router as agents_router
from backend.api.case_management import router as case_management_router
from backend.api.cases import router as cases_router
from backend.api.health import router as health_router
from backend.api.image_analysis import (
    router as image_router,
)
from backend.api.prediction import (
    router as prediction_router,
)
from backend.api.rag import router as rag_router
from backend.api.safety import router as safety_router
from backend.auth.admin_routes import router as admin_router
from backend.auth.routes import router as auth_router
from backend.config import settings
from backend.core.logging_config import configure_logging
from backend.documents.routes import router as documents_router
from backend.evaluation.api import router as evaluation_router
from backend.evaluation.monitoring.logger import log_execution
from backend.history.routes import router as history_router
from backend.middleware.rate_limit import limiter

configure_logging(settings.log_level)

logger = logging.getLogger(__name__)

@asynccontextmanager
async def lifespan(app: FastAPI):

    logger.info(
        "%s starting...",
        settings.app_name,
    )

    yield

    logger.info(
        "%s shutting down...",
        settings.app_name,
    )

app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description=(
        "Research prototype for medical prediction, "
        "image analysis, NLP and Generative AI."
    ),
    lifespan=lifespan,
)

app.state.limiter = limiter
app.add_exception_handler(
    RateLimitExceeded,
    cast(Any, _rate_limit_exceeded_handler),
)


def _component_for_path(path: str) -> str:
    if path.startswith("/api/v1/cases"):
        return "Integrated Clinician Case Review"
    if path.startswith("/api/v1/prediction"):
        return "ANN Prediction"
    if path.startswith("/api/v1/image"):
        return "CNN Image Analysis"
    if path.startswith("/api/v1/nlp"):
        return "NLP Clinical Analysis"
    if path.startswith("/api/v1/rag"):
        return "RAG Retrieval"
    if path.startswith("/api/v1/safety"):
        return "Safety Guardrails"
    if path.startswith("/api/v1/health"):
        return "Health Check"
    return "API"


@app.middleware("http")
async def record_execution_metrics(request: Request, call_next):
    path = request.url.path
    if path == "/api/v1/evaluation/monitoring":
        return await call_next(request)

    start = time.perf_counter()
    request_id = request.headers.get("x-request-id", str(uuid.uuid4()))
    try:
        response = await call_next(request)
    except Exception:
        latency = time.perf_counter() - start
        log_execution(
            request_id=request_id,
            component=_component_for_path(path),
            status="failure",
            latency_seconds=latency,
            error_code="UNHANDLED_EXCEPTION",
        )
        raise

    latency = time.perf_counter() - start
    status = "success" if response.status_code < 400 else "failure"
    error_code = None if status == "success" else f"HTTP_{response.status_code}"
    log_execution(
        request_id=request_id,
        component=_component_for_path(path),
        status=status,
        latency_seconds=latency,
        error_code=error_code,
    )
    return response


app.include_router(health_router)
app.include_router(prediction_router)
app.include_router(image_router)
app.include_router(backend.api.nlp.router)
app.include_router(rag_router)
app.include_router(safety_router)
app.include_router(evaluation_router)
app.include_router(agents_router)
app.include_router(cases_router)
app.include_router(case_management_router)
app.include_router(auth_router)
app.include_router(admin_router)
app.include_router(history_router)
app.include_router(documents_router)
app.include_router(evaluation_router)
@app.get("/")
async def home():

    return {
        "application": settings.app_name,
        "version": settings.app_version,
        "message": "Welcome to MPIAS",
    }