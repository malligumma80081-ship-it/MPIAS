import datetime
import json
import logging
from pathlib import Path

LOG_DIR = Path("logs")
LOG_DIR.mkdir(exist_ok=True)

LOG_FILE = LOG_DIR / "mpiass_metrics.jsonl"

logger = logging.getLogger("mpiass.monitoring")
logger.setLevel(logging.INFO)


def log_execution(
    request_id: str,
    component: str,
    status: str,
    latency_seconds: float,
    error_code: str | None = None
):
    """
    Record operational metadata only.
    Never pass raw clinical text, patient details,
    uploaded documents, or model prompts here.
    """

    record = {
        "timestamp": datetime.datetime.now(datetime.UTC).isoformat(),
        "request_id": request_id,
        "component": component,
        "status": status,
        "latency_seconds": round(latency_seconds, 4),
        "error_code": error_code
    }

    with LOG_FILE.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record) + "\n")

    return record