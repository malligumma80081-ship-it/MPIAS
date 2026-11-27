import sys
from pathlib import Path
from typing import Annotated
from uuid import uuid4

from fastapi import APIRouter, File, HTTPException, UploadFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.schemas.rag import RAGQuestion
from backend.services.rag_service import ask_medical_question, ingest_document

router = APIRouter(prefix="/api/v1/rag", tags=["Medical RAG"])

UPLOAD_DIR = Path("datasets/medical_documents")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

MAX_FILE_SIZE = 20 * 1024 * 1024


@router.post("/ingest")
async def upload_medical_pdf(file: Annotated[UploadFile, File(...)]):
    if file.filename is None or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(400, "Only PDF files are supported.")

    contents = await file.read()

    if not contents or len(contents) > MAX_FILE_SIZE:
        raise HTTPException(400, "Empty file or file exceeds 20 MB.")

    if not contents.startswith(b"%PDF-"):
        raise HTTPException(400, "Invalid PDF file.")

    safe_name = f"{uuid4().hex}.pdf"
    file_path = UPLOAD_DIR / safe_name

    try:
        file_path.write_bytes(contents)
        result = ingest_document(str(file_path))
        return result

    except (OSError, ValueError, RuntimeError) as exc:
        raise HTTPException(500, detail=str(exc))


@router.post("/ask")
def ask_question(payload: RAGQuestion):
    try:
        return ask_medical_question(
            question=payload.question,
            source_name=payload.source_name
        )
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(500, detail=str(exc))