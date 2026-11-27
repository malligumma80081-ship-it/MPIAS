
from datetime import UTC, datetime

from pydantic import BaseModel


class HealthResponse(BaseModel):

    status: str

    application: str

    version: str

    environment: str

    timestamp: datetime

    database: str

def create_health_response(
    app_name: str,
    version: str,
    environment: str,
) -> HealthResponse:

    return HealthResponse(
        status="healthy",
        application=app_name,
        version=version,
        environment=environment,
        timestamp=datetime.now(UTC),
        database="not_checked",
    )