import hashlib
import io
import logging
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Literal
from uuid import uuid4

import pydicom
from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    UploadFile,
    status,
)
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, field_validator
from pydicom.errors import InvalidDicomError
from sqlalchemy import or_
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from backend.audit.logger import record_audit_event
from backend.auth.dependencies import get_current_user, require_roles
from backend.database.models.case import (
    CaseAnalysisRecord,
    CaseRecord,
    CaseReferenceRecord,
    CaseReviewRecord,
    CaseUploadRecord,
)
from backend.database.models.user import User
from backend.database.session import get_db
from backend.rag.case_references import delete_reference, index_reference
from backend.safety.phi_detector import detect_phi
from backend.services.case_analysis import analyze_case
from backend.services.case_documents import (
    MAX_CASE_FILES,
    MAX_CASE_UPLOAD_BYTES,
    MAX_FILE_BYTES,
    OCRUnavailableError,
    parse_case_file,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/cases", tags=["Case Management"])

CASE_UPLOAD_DIR = Path("private_uploads") / "cases"
CASE_REFERENCE_DIR = Path("private_uploads") / "references"
ALLOWED_SUFFIXES = {".jpg", ".jpeg", ".png", ".dcm", ".dicom", ".pdf", ".txt", ".csv"}
CURRENT_USER = Depends(get_current_user)
DATABASE_SESSION = Depends(get_db)
REVIEWER_OR_ADMIN = Depends(require_roles("clinician", "reviewer", "admin"))
ADMIN_USER = Depends(require_roles("admin"))


class CaseCreate(BaseModel):
    title: str = Field(min_length=1, max_length=120)
    notes: str | None = Field(default=None, max_length=2000)
    synthetic_data_confirmed: Literal[True]

    @field_validator("title")
    @classmethod
    def clean_title(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Case title cannot be empty.")
        return value


class CaseUpdate(BaseModel):
    title: str | None = Field(default=None, min_length=1, max_length=120)
    notes: str | None = Field(default=None, max_length=2000)
    status: Literal["open", "archived"] | None = None

    @field_validator("title")
    @classmethod
    def clean_title(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        if not value:
            raise ValueError("Case title cannot be empty.")
        return value


class UploadMetadataUpdate(BaseModel):
    filename: str = Field(min_length=1, max_length=255)

    @field_validator("filename")
    @classmethod
    def clean_filename(cls, value: str) -> str:
        filename = Path(value.replace("\\", "/")).name
        filename = re.sub(r"[\x00-\x1f\x7f]", "", filename).strip()
        if not filename:
            raise ValueError("Filename cannot be empty.")
        return filename[:255]


class AnalysisAnnotationUpdate(BaseModel):
    clinician_annotation: str | None = Field(default=None, max_length=4000)


class ReviewCreate(BaseModel):
    analysis_run_id: str = Field(min_length=1, max_length=36)
    reviewer_user_id: int = Field(gt=0)
    comments: str | None = Field(default=None, max_length=2000)


class ReviewDecision(BaseModel):
    status: Literal["approved", "rejected"]
    comments: str | None = Field(default=None, max_length=2000)


def _case_to_dict(item: CaseRecord, db: Session) -> dict:
    return {
        "case_id": item.id,
        "owner_user_id": item.owner_user_id,
        "title": item.title,
        "notes": item.notes,
        "status": item.status,
        "synthetic_data_confirmed": item.synthetic_data_confirmed,
        "upload_count": db.query(CaseUploadRecord).filter(
            CaseUploadRecord.case_id == item.id
        ).count(),
        "analysis_run_count": db.query(CaseAnalysisRecord).filter(
            CaseAnalysisRecord.case_id == item.id
        ).count(),
        "created_at": item.created_at,
        "updated_at": item.updated_at,
    }


def _upload_to_dict(item: CaseUploadRecord) -> dict:
    return {
        "upload_id": item.id,
        "case_id": item.case_id,
        "filename": item.filename,
        "file_type": item.file_type,
        "size_bytes": item.size_bytes,
        "sha256": item.sha256,
        "created_at": item.created_at,
    }


def _analysis_to_dict(item: CaseAnalysisRecord) -> dict:
    return {
        "analysis_run_id": item.id,
        "case_id": item.case_id,
        "created_by_user_id": item.created_by_user_id,
        "status": item.status,
        "result": item.result_data,
        "clinician_annotation": item.clinician_annotation,
        "created_at": item.created_at,
    }


def _review_to_dict(item: CaseReviewRecord) -> dict:
    return {
        "review_id": item.id,
        "case_id": item.case_id,
        "analysis_run_id": item.analysis_run_id,
        "requested_by_user_id": item.requested_by_user_id,
        "reviewer_user_id": item.reviewer_user_id,
        "status": item.status,
        "request_comments": item.request_comments,
        "review_comments": item.review_comments,
        "decision_by_user_id": item.decision_by_user_id,
        "created_at": item.created_at,
        "reviewed_at": item.reviewed_at,
    }


def _case_for_read(case_id: str, db: Session, user: User) -> CaseRecord:
    item = db.query(CaseRecord).filter(CaseRecord.id == case_id).first()
    if item is None:
        raise HTTPException(status_code=404, detail="Case not found.")
    if user.role == "admin" or item.owner_user_id == user.id:
        return item
    if user.role in {"clinician", "reviewer"}:
        assigned = db.query(CaseReviewRecord.id).filter(
            CaseReviewRecord.case_id == case_id,
            CaseReviewRecord.reviewer_user_id == user.id,
        ).first()
        if assigned:
            return item
    raise HTTPException(status_code=404, detail="Case not found.")


def _case_for_write(case_id: str, db: Session, user: User) -> CaseRecord:
    item = db.query(CaseRecord).filter(CaseRecord.id == case_id).first()
    if item is None:
        raise HTTPException(status_code=404, detail="Case not found.")
    if user.role != "admin" and item.owner_user_id != user.id:
        raise HTTPException(status_code=404, detail="Case not found.")
    return item


def _upload_path(item: CaseUploadRecord) -> Path:
    if Path(item.storage_key).name != item.storage_key:
        raise HTTPException(status_code=500, detail="Stored upload path is invalid.")
    path = CASE_UPLOAD_DIR / item.case_id / item.storage_key
    if path.resolve().parent != (CASE_UPLOAD_DIR / item.case_id).resolve():
        raise HTTPException(status_code=500, detail="Stored upload path is invalid.")
    return path


def _verified_upload_content(item: CaseUploadRecord) -> bytes:
    path = _upload_path(item)
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Stored upload is unavailable.")
    content = path.read_bytes()
    if (
        len(content) != item.size_bytes
        or hashlib.sha256(content).hexdigest() != item.sha256
    ):
        raise HTTPException(
            status_code=409,
            detail="Stored upload integrity check failed.",
        )
    return content


async def _read_and_parse(upload: UploadFile):
    try:
        filename = Path((upload.filename or "upload").replace("\\", "/")).name
        filename = re.sub(r"[\x00-\x1f\x7f]", "", filename).strip()[:255]
        if not filename or Path(filename).suffix.lower() not in ALLOWED_SUFFIXES:
            raise HTTPException(
                status_code=415,
                detail="Use a supported JPG, PNG, DICOM, PDF, TXT, or CSV file.",
            )
        content = await upload.read(MAX_FILE_BYTES + 1)
        if not content:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        if len(content) > MAX_FILE_BYTES:
            raise HTTPException(status_code=413, detail="File exceeds the 20 MB limit.")
        try:
            parsed = parse_case_file(filename, content)
        except OCRUnavailableError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error

        if Path(filename).suffix.lower() in {".dcm", ".dicom"}:
            try:
                dataset = pydicom.dcmread(
                    io.BytesIO(content),
                    stop_before_pixels=True,
                )
            except (EOFError, InvalidDicomError, OSError, ValueError) as error:
                raise HTTPException(
                    status_code=422,
                    detail="DICOM metadata could not be validated.",
                ) from error
            identifying_tags = (
                "PatientName",
                "PatientID",
                "PatientBirthDate",
                "PatientAddress",
                "OtherPatientIDs",
                "OtherPatientNames",
                "AccessionNumber",
                "ReferringPhysicianName",
            )
            if any(str(getattr(dataset, tag, "")).strip() for tag in identifying_tags):
                raise HTTPException(
                    status_code=422,
                    detail=(
                        "DICOM contains identifying metadata. De-identify it "
                        "before storing it."
                    ),
                )
            if str(getattr(dataset, "BurnedInAnnotation", "")).upper() == "YES":
                raise HTTPException(
                    status_code=422,
                    detail=(
                        "DICOM indicates burned-in annotations; de-identify "
                        "the image before storing it."
                    ),
                )

        if parsed.text and detect_phi(parsed.text):
            raise HTTPException(
                status_code=422,
                detail=(
                    "Possible direct identifiers were detected. De-identify the "
                    "file before storing it. Automated detection is incomplete."
                ),
            )
        return filename, content, parsed
    finally:
        await upload.close()


def _audit(
    db: Session,
    user: User,
    action: str,
    resource_type: str,
    resource_id: str,
):
    record_audit_event(
        db=db,
        user_id=user.id,
        action=action,
        resource_type=resource_type,
        resource_id=resource_id,
        status="SUCCESS",
    )


def _reference_to_dict(item: CaseReferenceRecord) -> dict:
    return {
        "reference_id": item.id,
        "title": item.title,
        "filename": item.filename,
        "chunks_indexed": item.chunks_indexed,
        "created_at": item.created_at,
        "updated_at": item.updated_at,
    }


def _reference_path(item: CaseReferenceRecord) -> Path:
    if Path(item.storage_key).name != item.storage_key:
        raise HTTPException(status_code=500, detail="Stored reference path is invalid.")
    path = CASE_REFERENCE_DIR / item.storage_key
    if path.resolve().parent != CASE_REFERENCE_DIR.resolve():
        raise HTTPException(status_code=500, detail="Stored reference path is invalid.")
    return path


@router.get("/references")
def list_references(
    db: Session = DATABASE_SESSION,
    user: User = CURRENT_USER,
):
    records = db.query(CaseReferenceRecord).order_by(
        CaseReferenceRecord.title.asc()
    ).all()
    return [_reference_to_dict(item) for item in records]


@router.get("/references/{reference_id}")
def read_reference(
    reference_id: str,
    db: Session = DATABASE_SESSION,
    user: User = CURRENT_USER,
):
    item = db.query(CaseReferenceRecord).filter(
        CaseReferenceRecord.id == reference_id
    ).first()
    if item is None:
        raise HTTPException(status_code=404, detail="Reference not found.")
    return _reference_to_dict(item)


@router.get("/references/{reference_id}/file")
def download_reference(
    reference_id: str,
    db: Session = DATABASE_SESSION,
    user: User = CURRENT_USER,
):
    item = db.query(CaseReferenceRecord).filter(
        CaseReferenceRecord.id == reference_id
    ).first()
    if item is None:
        raise HTTPException(status_code=404, detail="Reference not found.")
    path = _reference_path(item)
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Reference file is unavailable.")
    return FileResponse(path, filename=item.filename, media_type="application/pdf")


@router.put("/references/{reference_id}")
async def replace_reference(
    reference_id: str,
    file: Annotated[UploadFile, File(...)],
    title: Annotated[str, Form(min_length=1, max_length=120)],
    db: Session = DATABASE_SESSION,
    user: User = ADMIN_USER,
):
    item = db.query(CaseReferenceRecord).filter(
        CaseReferenceRecord.id == reference_id
    ).first()
    if item is None:
        raise HTTPException(status_code=404, detail="Reference not found.")
    filename = Path((file.filename or "").replace("\\", "/")).name
    if Path(filename).suffix.lower() != ".pdf":
        raise HTTPException(status_code=415, detail="References must be PDF files.")
    if not title.strip():
        raise HTTPException(status_code=422, detail="Reference title cannot be empty.")
    content = await file.read(MAX_FILE_BYTES + 1)
    await file.close()
    if not content.startswith(b"%PDF-"):
        raise HTTPException(status_code=422, detail="Reference is not a valid PDF.")
    if len(content) > MAX_FILE_BYTES:
        raise HTTPException(status_code=413, detail="PDF exceeds 20 MB.")
    try:
        parsed = parse_case_file(filename, content)
    except OCRUnavailableError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    if parsed.file_type != "pdf" or not parsed.pages:
        raise HTTPException(
            status_code=422,
            detail="Reference PDF contains no extractable text.",
        )
    old_path = _reference_path(item)
    old_title = item.title
    old_filename = item.filename
    new_key = f"{uuid4().hex}.pdf"
    new_path = CASE_REFERENCE_DIR / new_key
    CASE_REFERENCE_DIR.mkdir(parents=True, exist_ok=True)
    try:
        new_path.write_bytes(content)
        indexed = index_reference(title.strip(), parsed.pages, reference_id=item.id)
        item.title = title.strip()
        item.filename = filename[:255]
        item.storage_key = new_key
        item.chunks_indexed = int(indexed["chunks_indexed"])
        item.updated_at = datetime.now(UTC)
        db.commit()
    except (OSError, SQLAlchemyError, RuntimeError, ValueError) as error:
        db.rollback()
        new_path.unlink(missing_ok=True)
        try:
            if old_path.is_file():
                old_parsed = parse_case_file(old_filename, old_path.read_bytes())
                if old_parsed.pages:
                    index_reference(old_title, old_parsed.pages, reference_id=item.id)
            else:
                delete_reference(item.id)
        except (OSError, RuntimeError, ValueError):
            logger.exception("Could not restore the previous reference index")
        logger.exception("Reference replacement failed")
        raise HTTPException(
            status_code=503,
            detail="Reference replacement could not be completed.",
        ) from error
    try:
        old_path.unlink(missing_ok=True)
    except OSError as error:
        logger.exception("Updated reference but failed to remove its previous PDF")
        raise HTTPException(
            status_code=500,
            detail="Reference was updated, but its previous PDF could not be removed.",
        ) from error
    db.refresh(item)
    _audit(db, user, "CLINICIAN_REFERENCE_UPDATE", "CLINICAL_REFERENCE", item.id)
    return _reference_to_dict(item)


@router.delete(
    "/references/{reference_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
def remove_reference(
    reference_id: str,
    db: Session = DATABASE_SESSION,
    user: User = ADMIN_USER,
):
    item = db.query(CaseReferenceRecord).filter(
        CaseReferenceRecord.id == reference_id
    ).first()
    if item is None:
        raise HTTPException(status_code=404, detail="Reference not found.")
    path = _reference_path(item)
    filename = item.filename
    title = item.title
    try:
        delete_reference(item.id)
        db.delete(item)
        db.commit()
    except (SQLAlchemyError, RuntimeError) as error:
        db.rollback()
        try:
            if path.is_file():
                previous = parse_case_file(filename, path.read_bytes())
                if previous.pages:
                    index_reference(title, previous.pages, reference_id=reference_id)
        except (OSError, RuntimeError, ValueError):
            logger.exception("Could not restore reference index after deletion failure")
        raise HTTPException(
            status_code=503,
            detail="Reference could not be deleted.",
        ) from error
    try:
        path.unlink(missing_ok=True)
    except OSError as error:
        logger.exception("Deleted reference record but failed to remove its PDF")
        raise HTTPException(
            status_code=500,
            detail="Reference was deleted, but its stored PDF could not be removed.",
        ) from error
    _audit(db, user, "CLINICIAN_REFERENCE_DELETE", "CLINICAL_REFERENCE", reference_id)


@router.get("/reviews")
def list_case_reviews(
    db: Session = DATABASE_SESSION,
    user: User = CURRENT_USER,
):
    query = db.query(CaseReviewRecord)
    if user.role == "admin":
        pass
    elif user.role in {"clinician", "reviewer"}:
        query = query.filter(
            or_(
                CaseReviewRecord.reviewer_user_id == user.id,
                CaseReviewRecord.requested_by_user_id == user.id,
            )
        )
    else:
        query = query.filter(CaseReviewRecord.requested_by_user_id == user.id)
    records = query.order_by(CaseReviewRecord.created_at.desc()).all()
    return [_review_to_dict(item) for item in records]


@router.get("/reviewers")
def list_reviewers(
    db: Session = DATABASE_SESSION,
    user: User = CURRENT_USER,
):
    reviewers = db.query(User).filter(
        User.is_active.is_(True),
        User.role.in_(("clinician", "reviewer", "admin")),
    ).order_by(User.full_name.asc()).all()
    return [
        {"user_id": item.id, "full_name": item.full_name, "role": item.role}
        for item in reviewers
    ]


@router.post("", status_code=status.HTTP_201_CREATED)
def create_case(
    data: CaseCreate,
    db: Session = DATABASE_SESSION,
    user: User = CURRENT_USER,
):
    item = CaseRecord(
        id=str(uuid4()),
        owner_user_id=user.id,
        title=data.title,
        notes=data.notes.strip() if data.notes else None,
        synthetic_data_confirmed=True,
    )
    db.add(item)
    db.commit()
    db.refresh(item)
    _audit(db, user, "CASE_CREATE", "CASE", item.id)
    return _case_to_dict(item, db)


@router.get("")
def list_cases(
    db: Session = DATABASE_SESSION,
    user: User = CURRENT_USER,
):
    query = db.query(CaseRecord)
    if user.role == "admin":
        pass
    elif user.role in {"clinician", "reviewer"}:
        query = query.filter(
            or_(
                CaseRecord.owner_user_id == user.id,
                CaseRecord.id.in_(
                    db.query(CaseReviewRecord.case_id).filter(
                        CaseReviewRecord.reviewer_user_id == user.id
                    )
                ),
            )
        )
    else:
        query = query.filter(CaseRecord.owner_user_id == user.id)
    records = query.order_by(CaseRecord.updated_at.desc()).all()
    return [_case_to_dict(item, db) for item in records]


@router.get("/{case_id}")
def read_case(
    case_id: str,
    db: Session = DATABASE_SESSION,
    user: User = CURRENT_USER,
):
    return _case_to_dict(_case_for_read(case_id, db, user), db)


@router.patch("/{case_id}")
def update_case(
    case_id: str,
    data: CaseUpdate,
    db: Session = DATABASE_SESSION,
    user: User = CURRENT_USER,
):
    item = _case_for_write(case_id, db, user)
    changes = data.model_dump(exclude_unset=True)
    for key, value in changes.items():
        setattr(item, key, value.strip() if key == "notes" and value else value)
    item.updated_at = datetime.now(UTC)
    db.commit()
    db.refresh(item)
    _audit(db, user, "CASE_UPDATE", "CASE", item.id)
    return _case_to_dict(item, db)


@router.delete("/{case_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_case(
    case_id: str,
    db: Session = DATABASE_SESSION,
    user: User = CURRENT_USER,
):
    item = _case_for_write(case_id, db, user)
    completed_review = db.query(CaseReviewRecord.id).filter(
        CaseReviewRecord.case_id == case_id,
        CaseReviewRecord.status != "pending",
    ).first()
    if completed_review and user.role != "admin":
        raise HTTPException(
            status_code=409,
            detail=(
                "A completed clinician review prevents owner deletion; "
                "archive the case or ask an administrator."
            ),
        )
    uploads = db.query(CaseUploadRecord).filter(
        CaseUploadRecord.case_id == case_id
    ).all()
    analysis_ids = [
        row[0]
        for row in db.query(CaseAnalysisRecord.id).filter(
            CaseAnalysisRecord.case_id == case_id
        ).all()
    ]
    db.query(CaseReviewRecord).filter(
        CaseReviewRecord.case_id == case_id
    ).delete(synchronize_session=False)
    if analysis_ids:
        db.query(CaseAnalysisRecord).filter(
            CaseAnalysisRecord.id.in_(analysis_ids)
        ).delete(synchronize_session=False)
    db.query(CaseUploadRecord).filter(
        CaseUploadRecord.case_id == case_id
    ).delete(synchronize_session=False)
    db.delete(item)
    db.commit()
    for upload in uploads:
        try:
            _upload_path(upload).unlink(missing_ok=True)
        except OSError as error:
            logger.exception("Could not remove case upload after deletion")
            raise HTTPException(
                status_code=500,
                detail="Case records were deleted, but a stored file could not be removed.",
            ) from error
    _audit(db, user, "CASE_DELETE", "CASE", case_id)


@router.post("/{case_id}/uploads", status_code=status.HTTP_201_CREATED)
async def create_upload(
    case_id: str,
    file: Annotated[UploadFile, File(...)],
    synthetic_data_confirmed: Annotated[bool, Form(...)],
    db: Session = DATABASE_SESSION,
    user: User = CURRENT_USER,
):
    item = _case_for_write(case_id, db, user)
    if not synthetic_data_confirmed or not item.synthetic_data_confirmed:
        raise HTTPException(
            status_code=400,
            detail="Confirm that the upload is synthetic or de-identified.",
        )
    current_uploads = db.query(CaseUploadRecord).filter(
        CaseUploadRecord.case_id == case_id
    ).all()
    if len(current_uploads) >= MAX_CASE_FILES:
        raise HTTPException(status_code=413, detail="Case upload limit reached.")
    filename, content, parsed = await _read_and_parse(file)
    if sum(upload.size_bytes for upload in current_uploads) + len(content) > MAX_CASE_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Combined uploads exceed 50 MB.",
        )
    file_id = str(uuid4())
    storage_key = f"{uuid4().hex}{Path(filename).suffix.lower()}"
    directory = CASE_UPLOAD_DIR / item.id
    destination = directory / storage_key
    directory.mkdir(parents=True, exist_ok=True)
    item.updated_at = datetime.now(UTC)
    try:
        destination.write_bytes(content)
        record = CaseUploadRecord(
            id=file_id,
            case_id=item.id,
            uploaded_by_user_id=user.id,
            filename=filename,
            file_type=parsed.file_type,
            storage_key=storage_key,
            size_bytes=len(content),
            sha256=hashlib.sha256(content).hexdigest(),
        )
        db.add(record)
        db.commit()
        db.refresh(record)
    except (OSError, SQLAlchemyError) as error:
        db.rollback()
        destination.unlink(missing_ok=True)
        logger.exception("Case upload could not be stored")
        raise HTTPException(
            status_code=500,
            detail="Case upload could not be stored.",
        ) from error
    _audit(db, user, "CASE_UPLOAD_CREATE", "CASE_UPLOAD", record.id)
    return _upload_to_dict(record)


@router.get("/{case_id}/uploads")
def list_uploads(
    case_id: str,
    db: Session = DATABASE_SESSION,
    user: User = CURRENT_USER,
):
    _case_for_read(case_id, db, user)
    records = db.query(CaseUploadRecord).filter(
        CaseUploadRecord.case_id == case_id
    ).order_by(CaseUploadRecord.created_at.asc()).all()
    return [_upload_to_dict(item) for item in records]


@router.get("/{case_id}/uploads/{upload_id}/file")
def read_upload_file(
    case_id: str,
    upload_id: str,
    db: Session = DATABASE_SESSION,
    user: User = CURRENT_USER,
):
    _case_for_read(case_id, db, user)
    item = db.query(CaseUploadRecord).filter(
        CaseUploadRecord.id == upload_id,
        CaseUploadRecord.case_id == case_id,
    ).first()
    if item is None:
        raise HTTPException(status_code=404, detail="Upload not found.")
    path = _upload_path(item)
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Stored upload is unavailable.")
    _verified_upload_content(item)
    return FileResponse(path, filename=item.filename)


@router.patch("/{case_id}/uploads/{upload_id}")
def update_upload_metadata(
    case_id: str,
    upload_id: str,
    data: UploadMetadataUpdate,
    db: Session = DATABASE_SESSION,
    user: User = CURRENT_USER,
):
    case = _case_for_write(case_id, db, user)
    item = db.query(CaseUploadRecord).filter(
        CaseUploadRecord.id == upload_id,
        CaseUploadRecord.case_id == case_id,
    ).first()
    if item is None:
        raise HTTPException(status_code=404, detail="Upload not found.")
    if Path(data.filename).suffix.lower() != Path(item.filename).suffix.lower():
        raise HTTPException(
            status_code=422,
            detail="Changing a file extension requires replacing the file.",
        )
    item.filename = data.filename
    case.updated_at = datetime.now(UTC)
    db.commit()
    db.refresh(item)
    _audit(db, user, "CASE_UPLOAD_UPDATE", "CASE_UPLOAD", item.id)
    return _upload_to_dict(item)


@router.put("/{case_id}/uploads/{upload_id}/file")
async def replace_upload_file(
    case_id: str,
    upload_id: str,
    file: Annotated[UploadFile, File(...)],
    synthetic_data_confirmed: Annotated[bool, Form(...)],
    db: Session = DATABASE_SESSION,
    user: User = CURRENT_USER,
):
    case = _case_for_write(case_id, db, user)
    if not synthetic_data_confirmed or not case.synthetic_data_confirmed:
        raise HTTPException(
            status_code=400,
            detail="Confirm that the upload is synthetic or de-identified.",
        )
    item = db.query(CaseUploadRecord).filter(
        CaseUploadRecord.id == upload_id,
        CaseUploadRecord.case_id == case_id,
    ).first()
    if item is None:
        raise HTTPException(status_code=404, detail="Upload not found.")
    filename, content, parsed = await _read_and_parse(file)
    other_uploads = db.query(CaseUploadRecord).filter(
        CaseUploadRecord.case_id == case_id,
        CaseUploadRecord.id != item.id,
    ).all()
    if sum(upload.size_bytes for upload in other_uploads) + len(content) > MAX_CASE_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Combined uploads exceed 50 MB.")
    new_key = f"{uuid4().hex}{Path(filename).suffix.lower()}"
    new_path = CASE_UPLOAD_DIR / item.case_id / new_key
    old_path = _upload_path(item)
    try:
        new_path.write_bytes(content)
        item.filename = filename
        item.file_type = parsed.file_type
        item.storage_key = new_key
        item.size_bytes = len(content)
        item.sha256 = hashlib.sha256(content).hexdigest()
        case.updated_at = datetime.now(UTC)
        db.commit()
    except (OSError, SQLAlchemyError) as error:
        db.rollback()
        new_path.unlink(missing_ok=True)
        logger.exception("Case upload replacement failed")
        raise HTTPException(
            status_code=500,
            detail="Case upload replacement could not be completed.",
        ) from error
    try:
        old_path.unlink(missing_ok=True)
    except OSError as error:
        logger.exception("Replaced upload but failed to remove its previous file")
        raise HTTPException(
            status_code=500,
            detail="Upload was replaced, but its previous file could not be removed.",
        ) from error
    db.refresh(item)
    _audit(db, user, "CASE_UPLOAD_REPLACE", "CASE_UPLOAD", item.id)
    return _upload_to_dict(item)


@router.delete(
    "/{case_id}/uploads/{upload_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
def delete_upload(
    case_id: str,
    upload_id: str,
    db: Session = DATABASE_SESSION,
    user: User = CURRENT_USER,
):
    case = _case_for_write(case_id, db, user)
    item = db.query(CaseUploadRecord).filter(
        CaseUploadRecord.id == upload_id,
        CaseUploadRecord.case_id == case_id,
    ).first()
    if item is None:
        raise HTTPException(status_code=404, detail="Upload not found.")
    file_path = _upload_path(item)
    db.delete(item)
    case.updated_at = datetime.now(UTC)
    db.commit()
    try:
        file_path.unlink(missing_ok=True)
    except OSError as error:
        logger.exception("Deleted upload record but failed to remove its file")
        raise HTTPException(
            status_code=500,
            detail="Upload record was deleted, but its stored file could not be removed.",
        ) from error
    _audit(db, user, "CASE_UPLOAD_DELETE", "CASE_UPLOAD", upload_id)


@router.post("/{case_id}/analysis-runs", status_code=status.HTTP_201_CREATED)
def create_analysis_run(
    case_id: str,
    db: Session = DATABASE_SESSION,
    user: User = CURRENT_USER,
):
    _case_for_write(case_id, db, user)
    uploads = db.query(CaseUploadRecord).filter(
        CaseUploadRecord.case_id == case_id
    ).order_by(CaseUploadRecord.created_at.asc()).all()
    if not uploads:
        raise HTTPException(status_code=400, detail="Upload case files first.")
    parsed_files = []
    try:
        for upload in uploads:
            parsed_files.append(
                parse_case_file(upload.filename, _verified_upload_content(upload))
            )
        result = analyze_case(parsed_files)
    except OCRUnavailableError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except FileNotFoundError as error:
        raise HTTPException(
            status_code=503,
            detail="A required model artifact is unavailable.",
        ) from error
    except (RuntimeError, OSError) as error:
        logger.exception("Case analysis run could not complete")
        raise HTTPException(
            status_code=503,
            detail="A required local analysis component is unavailable.",
        ) from error

    run_id = str(uuid4())
    result["case_id"] = case_id
    result["analysis_run_id"] = run_id
    result["patient_data_persisted"] = True
    result["source_uploads"] = [
        {
            "upload_id": upload.id,
            "filename": upload.filename,
            "sha256": upload.sha256,
        }
        for upload in uploads
    ]
    record = CaseAnalysisRecord(
        id=run_id,
        case_id=case_id,
        created_by_user_id=user.id,
        status=result["status"],
        result_data=result,
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    _audit(db, user, "CASE_ANALYSIS_CREATE", "CASE_ANALYSIS_RUN", record.id)
    return _analysis_to_dict(record)


@router.get("/{case_id}/analysis-runs")
def list_analysis_runs(
    case_id: str,
    db: Session = DATABASE_SESSION,
    user: User = CURRENT_USER,
):
    _case_for_read(case_id, db, user)
    records = db.query(CaseAnalysisRecord).filter(
        CaseAnalysisRecord.case_id == case_id
    ).order_by(CaseAnalysisRecord.created_at.desc()).all()
    return [_analysis_to_dict(item) for item in records]


@router.get("/{case_id}/analysis-runs/{run_id}")
def read_analysis_run(
    case_id: str,
    run_id: str,
    db: Session = DATABASE_SESSION,
    user: User = CURRENT_USER,
):
    _case_for_read(case_id, db, user)
    item = db.query(CaseAnalysisRecord).filter(
        CaseAnalysisRecord.id == run_id,
        CaseAnalysisRecord.case_id == case_id,
    ).first()
    if item is None:
        raise HTTPException(status_code=404, detail="Analysis run not found.")
    return _analysis_to_dict(item)


@router.patch("/{case_id}/analysis-runs/{run_id}")
def update_analysis_annotation(
    case_id: str,
    run_id: str,
    data: AnalysisAnnotationUpdate,
    db: Session = DATABASE_SESSION,
    user: User = CURRENT_USER,
):
    _case_for_read(case_id, db, user)
    if user.role != "admin":
        is_owner = db.query(CaseRecord.id).filter(
            CaseRecord.id == case_id,
            CaseRecord.owner_user_id == user.id,
        ).first()
        is_assigned_reviewer = db.query(CaseReviewRecord.id).filter(
            CaseReviewRecord.case_id == case_id,
            CaseReviewRecord.reviewer_user_id == user.id,
        ).first()
        if not is_owner and not is_assigned_reviewer:
            raise HTTPException(status_code=404, detail="Analysis run not found.")
    item = db.query(CaseAnalysisRecord).filter(
        CaseAnalysisRecord.id == run_id,
        CaseAnalysisRecord.case_id == case_id,
    ).first()
    if item is None:
        raise HTTPException(status_code=404, detail="Analysis run not found.")
    item.clinician_annotation = data.clinician_annotation
    db.commit()
    db.refresh(item)
    _audit(db, user, "CASE_ANALYSIS_ANNOTATE", "CASE_ANALYSIS_RUN", item.id)
    return _analysis_to_dict(item)


@router.delete(
    "/{case_id}/analysis-runs/{run_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
def delete_analysis_run(
    case_id: str,
    run_id: str,
    db: Session = DATABASE_SESSION,
    user: User = CURRENT_USER,
):
    _case_for_write(case_id, db, user)
    item = db.query(CaseAnalysisRecord).filter(
        CaseAnalysisRecord.id == run_id,
        CaseAnalysisRecord.case_id == case_id,
    ).first()
    if item is None:
        raise HTTPException(status_code=404, detail="Analysis run not found.")
    completed_review = db.query(CaseReviewRecord.id).filter(
        CaseReviewRecord.analysis_run_id == run_id,
        CaseReviewRecord.status != "pending",
    ).first()
    if completed_review and user.role != "admin":
        raise HTTPException(
            status_code=409,
            detail="A completed clinician review prevents deleting this run.",
        )
    db.query(CaseReviewRecord).filter(
        CaseReviewRecord.analysis_run_id == run_id
    ).delete(synchronize_session=False)
    db.delete(item)
    db.commit()
    _audit(db, user, "CASE_ANALYSIS_DELETE", "CASE_ANALYSIS_RUN", run_id)


@router.post("/{case_id}/reviews", status_code=status.HTTP_201_CREATED)
def create_case_review(
    case_id: str,
    data: ReviewCreate,
    db: Session = DATABASE_SESSION,
    user: User = CURRENT_USER,
):
    _case_for_write(case_id, db, user)
    analysis = db.query(CaseAnalysisRecord).filter(
        CaseAnalysisRecord.id == data.analysis_run_id,
        CaseAnalysisRecord.case_id == case_id,
    ).first()
    if analysis is None:
        raise HTTPException(
            status_code=404,
            detail="Analysis run not found for this case.",
        )
    reviewer = db.query(User).filter(
        User.id == data.reviewer_user_id,
        User.is_active.is_(True),
        User.role.in_(("clinician", "reviewer", "admin")),
    ).first()
    if reviewer is None:
        raise HTTPException(
            status_code=422,
            detail="Select an active reviewer or administrator.",
        )
    if reviewer.id == user.id:
        raise HTTPException(
            status_code=422,
            detail="A case owner cannot review their own case.",
        )
    item = CaseReviewRecord(
        id=str(uuid4()),
        case_id=case_id,
        analysis_run_id=analysis.id,
        requested_by_user_id=user.id,
        reviewer_user_id=reviewer.id,
        status="pending",
        request_comments=data.comments.strip() if data.comments else None,
    )
    db.add(item)
    db.commit()
    db.refresh(item)
    _audit(db, user, "CASE_REVIEW_CREATE", "CASE_REVIEW", item.id)
    return _review_to_dict(item)


@router.get("/reviews/{review_id}")
def read_case_review(
    review_id: str,
    db: Session = DATABASE_SESSION,
    user: User = CURRENT_USER,
):
    item = db.query(CaseReviewRecord).filter(
        CaseReviewRecord.id == review_id
    ).first()
    if item is None:
        raise HTTPException(status_code=404, detail="Case review not found.")
    if user.role != "admin" and user.id not in {
        item.requested_by_user_id,
        item.reviewer_user_id,
    }:
        raise HTTPException(status_code=404, detail="Case review not found.")
    return _review_to_dict(item)


@router.patch("/reviews/{review_id}")
def decide_case_review(
    review_id: str,
    data: ReviewDecision,
    db: Session = DATABASE_SESSION,
    user: User = REVIEWER_OR_ADMIN,
):
    item = db.query(CaseReviewRecord).filter(
        CaseReviewRecord.id == review_id
    ).first()
    if item is None:
        raise HTTPException(status_code=404, detail="Case review not found.")
    if user.role != "admin" and item.reviewer_user_id != user.id:
        raise HTTPException(status_code=404, detail="Case review not found.")
    if item.status != "pending":
        raise HTTPException(
            status_code=409,
            detail="This review has already been decided.",
        )
    if item.requested_by_user_id == user.id:
        raise HTTPException(
            status_code=409,
            detail="The requester cannot decide their own review.",
        )
    item.status = data.status
    item.review_comments = data.comments.strip() if data.comments else None
    item.decision_by_user_id = user.id
    item.reviewed_at = datetime.now(UTC)
    db.commit()
    db.refresh(item)
    _audit(db, user, "CASE_REVIEW_DECIDE", "CASE_REVIEW", item.id)
    return _review_to_dict(item)


@router.delete("/reviews/{review_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_case_review(
    review_id: str,
    db: Session = DATABASE_SESSION,
    user: User = CURRENT_USER,
):
    item = db.query(CaseReviewRecord).filter(
        CaseReviewRecord.id == review_id
    ).first()
    if item is None:
        raise HTTPException(status_code=404, detail="Case review not found.")
    if user.role != "admin" and (
        item.requested_by_user_id != user.id or item.status != "pending"
    ):
        raise HTTPException(status_code=404, detail="Case review not found.")
    db.delete(item)
    db.commit()
    _audit(db, user, "CASE_REVIEW_DELETE", "CASE_REVIEW", review_id)
