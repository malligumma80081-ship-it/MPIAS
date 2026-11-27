from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, EmailStr, Field, field_validator
from sqlalchemy import func
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from backend.audit.logger import record_audit_event
from backend.auth.dependencies import require_roles
from backend.auth.security import hash_password
from backend.database.models.case import (
    CaseAnalysisRecord,
    CaseRecord,
    CaseReferenceRecord,
    CaseReviewRecord,
    CaseUploadRecord,
)
from backend.database.models.record import AuditRecord, DocumentRecord, PredictionRecord
from backend.database.models.user import User
from backend.database.session import get_db

router = APIRouter(
    prefix="/api/v1/admin",
    tags=["Administration"],
)
ADMIN_USER = Depends(require_roles("admin"))
DATABASE_SESSION = Depends(get_db)


class AdminUserCreate(BaseModel):
    email: EmailStr
    full_name: str = Field(min_length=2, max_length=150)
    password: str = Field(min_length=12, max_length=128)
    role: Literal["admin", "clinician", "reviewer", "researcher"] = "researcher"

    @field_validator("full_name")
    @classmethod
    def clean_name(cls, value: str) -> str:
        value = value.strip()
        if len(value) < 2:
            raise ValueError("Full name must contain at least two characters.")
        return value


class AdminUserUpdate(BaseModel):
    email: EmailStr | None = None
    full_name: str | None = Field(default=None, min_length=2, max_length=150)
    password: str | None = Field(default=None, min_length=12, max_length=128)
    role: Literal["admin", "clinician", "reviewer", "researcher"] | None = None
    is_active: bool | None = None

    @field_validator("full_name")
    @classmethod
    def clean_name(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        if len(value) < 2:
            raise ValueError("Full name must contain at least two characters.")
        return value


def _user_to_dict(user: User) -> dict:
    return {
        "id": user.id,
        "email": user.email,
        "full_name": user.full_name,
        "role": user.role,
        "is_active": user.is_active,
        "created_at": user.created_at,
    }


def _active_admin_count(db: Session) -> int:
    return db.query(func.count(User.id)).filter(
        User.role == "admin",
        User.is_active.is_(True),
    ).scalar() or 0


@router.get("/dashboard")
def admin_dashboard(admin=ADMIN_USER):
    return {
        "message": "Admin access granted",
        "admin_id": admin.id,
    }


@router.post("/users", status_code=status.HTTP_201_CREATED)
def create_managed_user(
    data: AdminUserCreate,
    db: Session = DATABASE_SESSION,
    admin: User = ADMIN_USER,
):
    email = str(data.email).lower()
    existing = db.query(User.id).filter(
        func.lower(User.email) == email
    ).first()
    if existing:
        raise HTTPException(status_code=409, detail="Email is already registered.")
    user = User(
        email=email,
        full_name=data.full_name,
        hashed_password=hash_password(data.password),
        role=data.role,
    )
    db.add(user)
    try:
        db.commit()
        db.refresh(user)
    except IntegrityError as error:
        db.rollback()
        raise HTTPException(
            status_code=409,
            detail="Email is already registered.",
        ) from error
    record_audit_event(
        db,
        admin.id,
        "ADMIN_USER_CREATE",
        "USER",
        str(user.id),
        "SUCCESS",
    )
    return _user_to_dict(user)


@router.get("/users")
def list_managed_users(
    db: Session = DATABASE_SESSION,
    admin: User = ADMIN_USER,
):
    return [
        _user_to_dict(user)
        for user in db.query(User).order_by(User.id.asc()).all()
    ]


@router.get("/users/{user_id}")
def read_managed_user(
    user_id: int,
    db: Session = DATABASE_SESSION,
    admin: User = ADMIN_USER,
):
    user = db.query(User).filter(User.id == user_id).first()
    if user is None:
        raise HTTPException(status_code=404, detail="User not found.")
    return _user_to_dict(user)


@router.patch("/users/{user_id}")
def update_managed_user(
    user_id: int,
    data: AdminUserUpdate,
    db: Session = DATABASE_SESSION,
    admin: User = ADMIN_USER,
):
    user = db.query(User).filter(User.id == user_id).first()
    if user is None:
        raise HTTPException(status_code=404, detail="User not found.")
    changes = data.model_dump(exclude_unset=True, exclude_none=True)
    new_email = str(changes.get("email", user.email)).lower()
    email_owner = db.query(User.id).filter(
        func.lower(User.email) == new_email,
        User.id != user_id,
    ).first()
    if email_owner:
        raise HTTPException(status_code=409, detail="Email is already registered.")

    new_role = changes.get("role", user.role)
    new_active = changes.get("is_active", user.is_active)
    if user.role == "admin" and user.is_active and (
        new_role != "admin" or not new_active
    ) and _active_admin_count(db) <= 1:
        raise HTTPException(
            status_code=409,
            detail="At least one active administrator must remain.",
        )
    for key, value in changes.items():
        if key == "password":
            user.hashed_password = hash_password(value)
        elif key == "email":
            user.email = new_email
        else:
            setattr(user, key, value)
    try:
        db.commit()
        db.refresh(user)
    except IntegrityError as error:
        db.rollback()
        raise HTTPException(
            status_code=409,
            detail="User update conflicts with an existing account.",
        ) from error
    record_audit_event(
        db,
        admin.id,
        "ADMIN_USER_UPDATE",
        "USER",
        str(user.id),
        "SUCCESS",
    )
    return _user_to_dict(user)


@router.delete("/users/{user_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_managed_user(
    user_id: int,
    db: Session = DATABASE_SESSION,
    admin: User = ADMIN_USER,
):
    user = db.query(User).filter(User.id == user_id).first()
    if user is None:
        raise HTTPException(status_code=404, detail="User not found.")
    if user.id == admin.id:
        raise HTTPException(status_code=409, detail="Administrators cannot delete themselves.")
    if user.role == "admin" and user.is_active and _active_admin_count(db) <= 1:
        raise HTTPException(
            status_code=409,
            detail="At least one active administrator must remain.",
        )

    references = (
        (CaseRecord, CaseRecord.owner_user_id),
        (CaseUploadRecord, CaseUploadRecord.uploaded_by_user_id),
        (CaseAnalysisRecord, CaseAnalysisRecord.created_by_user_id),
        (CaseReviewRecord, CaseReviewRecord.requested_by_user_id),
        (CaseReviewRecord, CaseReviewRecord.reviewer_user_id),
        (CaseReviewRecord, CaseReviewRecord.decision_by_user_id),
        (CaseReferenceRecord, CaseReferenceRecord.indexed_by_user_id),
        (DocumentRecord, DocumentRecord.user_id),
        (PredictionRecord, PredictionRecord.user_id),
        (AuditRecord, AuditRecord.user_id),
    )
    if any(
        db.query(model.id).filter(column == user_id).first()
        for model, column in references
    ):
        raise HTTPException(
            status_code=409,
            detail="User has linked case, review, document, history, or audit records.",
        )
    deleted_user_id = user.id
    db.delete(user)
    db.commit()
    record_audit_event(
        db,
        admin.id,
        "ADMIN_USER_DELETE",
        "USER",
        str(deleted_user_id),
        "SUCCESS",
    )
