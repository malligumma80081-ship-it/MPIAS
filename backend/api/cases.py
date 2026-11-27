import logging
from pathlib import Path
from typing import Annotated
from uuid import uuid4

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from backend.audit.logger import record_audit_event
from backend.auth.dependencies import get_current_user, require_roles
from backend.database.models.case import CaseReferenceRecord
from backend.database.session import get_db
from backend.rag.case_references import delete_reference, index_reference
from backend.services.case_analysis import analyze_case
from backend.services.case_documents import (
    MAX_CASE_FILES,
    MAX_CASE_UPLOAD_BYTES,
    MAX_FILE_BYTES,
    OCRUnavailableError,
    parse_case_file,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/cases", tags=["Clinician Case Review"])
REFERENCE_STORAGE_DIR = Path("private_uploads") / "references"
CURRENT_USER = Depends(get_current_user)
DATABASE_SESSION = Depends(get_db)
ADMIN_USER = Depends(require_roles("admin"))


def _safe_filename(upload: UploadFile, index: int) -> str:
    filename = (upload.filename or f"upload_{index}").replace("\\", "/")
    return Path(filename).name


@router.post("/analyze")
async def analyze_uploaded_case(
    files: Annotated[list[UploadFile], File(...)],
    current_user=CURRENT_USER,
    db: Session = DATABASE_SESSION,
):
    if not files or len(files) > MAX_CASE_FILES:
        raise HTTPException(
            status_code=400,
            detail=f"Upload between 1 and {MAX_CASE_FILES} files.",
        )

    parsed_files = []
    total_bytes = 0
    try:
        for index, upload in enumerate(files, start=1):
            filename = _safe_filename(upload, index)
            content = await upload.read(MAX_FILE_BYTES + 1)
            if len(content) > MAX_FILE_BYTES:
                raise HTTPException(
                    status_code=413,
                    detail="A file exceeds the 20 MB limit.",
                )
            total_bytes += len(content)
            if total_bytes > MAX_CASE_UPLOAD_BYTES:
                raise HTTPException(
                    status_code=413,
                    detail="Combined uploads exceed 50 MB.",
                )
            parsed_files.append(parse_case_file(filename, content))

        result = analyze_case(parsed_files)
        record_audit_event(
            db=db,
            user_id=current_user.id,
            action="CLINICIAN_CASE_ANALYSIS",
            resource_type="CASE_ANALYSIS",
            resource_id=result["case_id"],
            status="SUCCESS",
            details=(
                f"file_count={result['file_count']}; "
                f"status={result['status']}; patient_data_persisted=false"
            ),
        )
        return result
    except OCRUnavailableError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except FileNotFoundError as error:
        raise HTTPException(
            status_code=503,
            detail="A required model artifact is unavailable.",
        ) from error
    except HTTPException:
        raise
    except (RuntimeError, OSError) as error:
        logger.exception("Clinician case analysis could not complete")
        raise HTTPException(
            status_code=503,
            detail="A required local analysis component is unavailable.",
        ) from error
    finally:
        for upload in files:
            await upload.close()


@router.post("/references")
async def upload_approved_reference(
    file: Annotated[UploadFile, File(...)],
    title: Annotated[str, Form(min_length=1, max_length=120)],
    admin=ADMIN_USER,
    db: Session = DATABASE_SESSION,
):
    filename = _safe_filename(file, 1)
    if Path(filename).suffix.lower() != ".pdf":
        raise HTTPException(
            status_code=415,
            detail="Approved references must be PDF files.",
        )

    content = await file.read(MAX_FILE_BYTES + 1)
    await file.close()
    if len(content) > MAX_FILE_BYTES:
        raise HTTPException(status_code=413, detail="PDF exceeds 20 MB.")

    reference_id = uuid4().hex
    storage_key = f"{uuid4().hex}.pdf"
    storage_path = REFERENCE_STORAGE_DIR / storage_key
    try:
        parsed = parse_case_file(filename, content)
        if parsed.file_type != "pdf" or not parsed.pages:
            raise ValueError("Reference PDF contains no extractable text.")
        REFERENCE_STORAGE_DIR.mkdir(parents=True, exist_ok=True)
        storage_path.write_bytes(content)
        result = index_reference(title.strip(), parsed.pages, reference_id)
        record = CaseReferenceRecord(
            id=reference_id,
            title=title.strip(),
            filename=filename[:255],
            storage_key=storage_key,
            indexed_by_user_id=admin.id,
            chunks_indexed=int(result["chunks_indexed"]),
        )
        db.add(record)
        db.commit()
        db.refresh(record)
    except OCRUnavailableError as error:
        storage_path.unlink(missing_ok=True)
        raise HTTPException(status_code=503, detail=str(error)) from error
    except ValueError as error:
        storage_path.unlink(missing_ok=True)
        raise HTTPException(status_code=422, detail=str(error)) from error
    except (RuntimeError, OSError, SQLAlchemyError) as error:
        db.rollback()
        storage_path.unlink(missing_ok=True)
        try:
            delete_reference(reference_id)
        except RuntimeError:
            logger.exception("Could not remove incomplete reference index")
        logger.exception("Approved reference indexing failed")
        raise HTTPException(
            status_code=503,
            detail="Reference indexing could not complete.",
        ) from error

    record_audit_event(
        db=db,
        user_id=admin.id,
        action="CLINICIAN_REFERENCE_INDEX",
        resource_type="CLINICAL_REFERENCE",
        resource_id=str(result["reference_id"]),
        status="SUCCESS",
        details=f"title_length={len(title.strip())}; chunks={result['chunks_indexed']}",
    )
    return result
