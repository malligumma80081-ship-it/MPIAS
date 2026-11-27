from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from backend.audit.logger import record_audit_event
from backend.auth.dependencies import get_current_user
from backend.database.models.record import PredictionRecord
from backend.database.session import get_db

DB_DEPENDENCY = Depends(get_db)
CURRENT_USER_DEPENDENCY = Depends(get_current_user)

router = APIRouter(
    prefix="/api/v1/history",
    tags=["History"]
)

class PredictionHistoryInput(BaseModel):
    module: str = Field(pattern="^(ann|cnn|nlp|rag|agent)$")
    model_version: str = Field(min_length=1, max_length=50)
    status: str = Field(pattern="^(success|failed|pending_review)$")
    result_metadata: dict = Field(default_factory=dict)

@router.post("/predictions")
def save_prediction_history(
    data: PredictionHistoryInput,
    db: Session = DB_DEPENDENCY,
    current_user=CURRENT_USER_DEPENDENCY
):
    # Keep metadata small and non-identifying.
    if len(str(data.result_metadata)) > 5000:
        from fastapi import HTTPException
        raise HTTPException(
            status_code=413,
            detail="Result metadata is too large."
        )

    record = PredictionRecord(
        user_id=current_user.id,
        module=data.module,
        model_version=data.model_version,
        status=data.status,
        result_metadata=data.result_metadata
    )

    db.add(record)
    db.commit()
    db.refresh(record)

    record_audit_event(
        db=db,
        user_id=current_user.id,
        action="SAVE_PREDICTION_HISTORY",
        resource_type="PREDICTION",
        resource_id=str(record.id),
        status="SUCCESS"
    )

    return {
        "id": record.id,
        "module": record.module,
        "model_version": record.model_version,
        "status": record.status,
        "created_at": record.created_at
    }

@router.get("/predictions")
def get_prediction_history(
    db: Session = DB_DEPENDENCY,
    current_user=CURRENT_USER_DEPENDENCY
):
    records = (
        db.query(PredictionRecord)
        .filter(PredictionRecord.user_id == current_user.id)
        .order_by(PredictionRecord.created_at.desc())
        .limit(100)
        .all()
    )

    return [
        {
            "id": item.id,
            "module": item.module,
            "model_version": item.model_version,
            "status": item.status,
            "created_at": item.created_at
        }
        for item in records
    ]