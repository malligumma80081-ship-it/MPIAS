import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.rag.chunking import create_chunks
from backend.rag.generator import generate_medical_summary
from backend.rag.pdf_loader import extract_pdf_text
from backend.rag.vector_store import store_chunks
from backend.safety.approval_service import create_review
from backend.safety.audit_logger import log_event
from backend.safety.citation_guardrails import validate_citations
from backend.safety.input_guardrails import validate_question
from backend.safety.output_guardrails import apply_output_guardrail
from backend.safety.phi_detector import detect_phi, redact_phi
from backend.safety.prompt_injection import validate_prompt_input

UPLOAD_DIR = Path("datasets/medical_documents")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


def ingest_document(pdf_path: str):
    pages = extract_pdf_text(pdf_path)

    if not pages:
        raise ValueError(
            "No selectable text found. This PDF may require OCR."
        )

    chunks = create_chunks(pages)

    source_name = Path(pdf_path).name

    stored_count = store_chunks(
        chunks=chunks,
        source_name=source_name
    )

    return {
        "filename": source_name,
        "pages_extracted": len(pages),
        "chunks_stored": stored_count
    }


from backend.rag.hybrid_retriever import hybrid_search
from backend.rag.reranker import rerank_evidence


def ask_medical_question(
    question: str,
    source_name: str | None = None
):
    # 1. Validate input
    valid, message = validate_question(question)

    if not valid:
        return {
            "status": "BLOCKED",
            "reason": message
        }

    # 2. Check suspicious instructions
    injection_check = validate_prompt_input(question)

    if not injection_check["allowed"]:
        log_event(
            "PROMPT_INJECTION_BLOCKED",
            question,
            "BLOCKED"
        )

        return {
            "status": "BLOCKED",
            "reason": injection_check["reason"]
        }

    # 3. Detect and redact basic PHI patterns
    phi_findings = detect_phi(question)
    safe_question = redact_phi(question)

    # 4. Retrieve and rerank evidence
    candidates = hybrid_search(
        question=safe_question,
        source_name=source_name,
        top_k=10
    )

    evidence = rerank_evidence(
        question=safe_question,
        candidates=candidates,
        top_k=4
    )

    # 5. Generate answer
    generated = generate_medical_summary(
        question=safe_question,
        evidence=evidence
    )

    answer = generated["answer"]
    evidence_map = generated["evidence_map"]

    # 6. Validate citations
    citation_check = validate_citations(
        answer,
        evidence_map
    )

    # 7. Check output
    output_check = apply_output_guardrail(answer)

    # 8. Require human approval
    review_id = create_review(answer)

    if not citation_check["all_ids_exist"] or not citation_check["has_citations"] and evidence:
        output_status = "FLAGGED_FOR_REVIEW"
    else:
        output_status = output_check["status"]

    # 9. Record audit event
    log_event(
        "RAG_GENERATION",
        question,
        output_status
    )

    return {
        "status": output_status,
        "answer": answer,
        "citations": evidence_map,
        "phi_patterns_detected": len(phi_findings),
        "citation_validation": citation_check,
        "safety_check": output_check["safety_check"],
        "review_id": review_id,
        "human_review_required": True
    }