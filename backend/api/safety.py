import sys
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from backend.auth.dependencies import require_roles

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.safety.approval_service import get_review, list_reviews, update_review
from backend.safety.input_guardrails import validate_question
from backend.safety.output_guardrails import apply_output_guardrail
from backend.safety.phi_detector import detect_phi
from backend.safety.prompt_injection import detect_prompt_injection
from backend.schemas.safety import ReviewRequest

router = APIRouter(
    prefix="/api/v1/safety",
    tags=["Safety and Review"]
)
REVIEWER_OR_ADMIN = Depends(require_roles("reviewer", "admin"))


class GuardrailCheckRequest(BaseModel):
    text: str = Field(min_length=1, max_length=5000)


@router.get("/reviews")
def read_reviews(limit: int = 50, reviewer=REVIEWER_OR_ADMIN):
    reviews = list_reviews(limit=limit)
    pending = sum(1 for r in reviews if r.get("status") == "PENDING_REVIEW")
    approved = sum(1 for r in reviews if r.get("status") == "APPROVED")
    rejected = sum(1 for r in reviews if r.get("status") == "REJECTED")
    return {
        "total": len(reviews),
        "pending": pending,
        "approved": approved,
        "rejected": rejected,
        "reviews": reviews,
    }


@router.get("/reviews/{review_id}")
def read_review(review_id: str, reviewer=REVIEWER_OR_ADMIN):
    review = get_review(review_id)

    if not review:
        raise HTTPException(
            status_code=404,
            detail="Review not found."
        )

    return review


@router.post("/reviews/{review_id}/decision")
def review_decision(
    review_id: str,
    payload: ReviewRequest,
    reviewer=REVIEWER_OR_ADMIN,
):
    if payload.status not in {"APPROVED", "REJECTED"}:
        raise HTTPException(
            status_code=400,
            detail="Status must be APPROVED or REJECTED."
        )

    updated = update_review(
        review_id=review_id,
        status=payload.status,
        reviewer=payload.reviewer,
        comments=payload.comments
    )

    if not updated:
        raise HTTPException(
            status_code=409,
            detail="Review not found or no longer pending."
        )

    return {
        "review_id": review_id,
        "status": payload.status
    }


@router.post("/guardrails/check")
def check_guardrails(payload: GuardrailCheckRequest):
    text = payload.text
    valid_input, input_message = validate_question(text)
    phi_findings = detect_phi(text)
    injection = detect_prompt_injection(text)
    output_check = apply_output_guardrail(text)

    injection_detected = bool(injection.get("suspicious"))
    flags = []
    if not valid_input:
        flags.append(input_message)
    if phi_findings:
        flags.extend([f"PHI pattern: {f['type']}" for f in phi_findings])
    if injection_detected:
        flags.append("Prompt injection pattern detected")
    if not output_check["safety_check"]["passed"]:
        flags.extend(output_check["safety_check"]["warnings"])

    return {
        "input_validation": {"passed": valid_input, "message": input_message},
        "phi_detection": {"passed": len(phi_findings) == 0, "findings": phi_findings},
        "prompt_injection": {
            "passed": not injection_detected,
            "detected": injection_detected,
            "matched_patterns": injection.get("matched_patterns", []),
        },
        "output_safety": output_check["safety_check"],
        "overall_passed": len(flags) == 0,
        "flags": flags,
    }