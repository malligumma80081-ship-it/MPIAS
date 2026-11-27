from sqlalchemy.orm import Session

from backend.database.models.record import AuditRecord


def record_audit_event(
    db: Session,
    user_id: int | None,
    action: str,
    resource_type: str,
    resource_id: str | None,
    status: str,
    details: str | None = None
):
    event = AuditRecord(
        user_id=user_id,
        action=action,
        resource_type=resource_type,
        resource_id=resource_id,
        status=status,
        details=details
    )

    db.add(event)
    db.commit()
    db.refresh(event)

    return event