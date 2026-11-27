import sys
from pathlib import Path

from fastapi import APIRouter

from backend.evaluation.monitoring.summary import get_monitoring_summary

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
router = APIRouter(
    prefix="/api/v1/evaluation",
    tags=["MPIAS Evaluation"]
)


@router.get("/monitoring")
def monitoring_dashboard_data():
    return get_monitoring_summary()