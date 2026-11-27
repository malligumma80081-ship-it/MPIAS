from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from backend.audit.logger import record_audit_event
from backend.auth.dependencies import get_current_user
from backend.database.models.record import DocumentRecord
from backend.database.session import get_db

router = APIRouter(
    prefix="/api/v1/documents",
    tags=["Documents"]
)

STORAGE_DIR = Path("private_uploads")
STORAGE_DIR.mkdir(exist_ok=True)

MAX_FILE_SIZE = 5 * 1024 * 1024
PDF_FILE = File(...)
DATABASE_SESSION = Depends(get_db)
AUTHENTICATED_USER = Depends(get_current_user)

@router.post("/upload")
async def upload_document(
    file: UploadFile = PDF_FILE,
    db: Session = DATABASE_SESSION,
    current_user=AUTHENTICATED_USER
):
    original_name = Path(file.filename or "").name

    if not original_name.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=415,
            detail="Only PDF documents are accepted."
        )

    if file.content_type not in (
        "application/pdf",
        "application/octet-stream"
    ):
        raise HTTPException(
            status_code=415,
            detail="Unsupported content type."
        )

    content = await file.read(MAX_FILE_SIZE + 1)

    if not content:
        raise HTTPException(
            status_code=400,
            detail="Empty file."
        )

    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="File exceeds the 5 MB limit."
        )

    if not content.startswith(b"%PDF-"):
        raise HTTPException(
            status_code=400,
            detail="File does not have a valid PDF header."
        )

    storage_key = f"{uuid4().hex}.pdf"
    storage_path = STORAGE_DIR / storage_key

    try:
        storage_path.write_bytes(content)

        record = DocumentRecord(
            user_id=current_user.id,
            filename=original_name[:255],
            file_type="pdf",
            storage_key=storage_key,
            status="uploaded"
        )

        db.add(record)
        db.commit()
        db.refresh(record)

    except (OSError, SQLAlchemyError):
        db.rollback()
        storage_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=500,
            detail="Document upload could not be completed."
        )

    record_audit_event(
        db=db,
        user_id=current_user.id,
        action="DOCUMENT_UPLOAD",
        resource_type="DOCUMENT",
        resource_id=str(record.id),
        status="SUCCESS"
    )

    return {
        "document_id": record.id,
        "status": record.status,
        "file_type": record.file_type
    }

@router.get("/")
def list_documents(
    db: Session = DATABASE_SESSION,
    current_user=AUTHENTICATED_USER
):
    records = (
        db.query(DocumentRecord)
        .filter(DocumentRecord.user_id == current_user.id)
        .order_by(DocumentRecord.created_at.desc())
        .limit(100)
        .all()
    )

    return [
        {
            "document_id": item.id,
            "filename": item.filename,
            "status": item.status,
            "created_at": item.created_at
        }
        for item in records
    ]