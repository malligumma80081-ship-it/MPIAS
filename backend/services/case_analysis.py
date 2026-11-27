from typing import Any
from uuid import uuid4

import httpx
import ollama

from backend.rag.case_generator import generate_clinician_review
from backend.rag.case_references import search_references
from backend.safety.citation_guardrails import validate_citations
from backend.safety.output_guardrails import apply_output_guardrail
from backend.safety.phi_detector import detect_phi
from backend.safety.prompt_injection import validate_prompt_input
from backend.services.ann_service import predict_diabetes_risk
from backend.services.case_documents import (
    MAX_CASE_TEXT_CHARACTERS,
    ParsedCaseFile,
)
from backend.services.cnn_service import predict_image
from backend.services.nlp_service import analyze_clinical_text

CLINICAL_DISCLAIMER = (
    "Research decision-support draft only. Not a diagnosis, treatment plan, "
    "or substitute for a qualified clinician's judgment."
)


def _case_facts(
    cnn_results: list[dict[str, Any]],
    ann_result: dict[str, Any] | None,
    nlp_result: dict[str, Any] | None,
) -> dict[str, Any]:
    facts: dict[str, Any] = {
        "xray_model_outputs": cnn_results,
        "ann_model_output": ann_result,
    }
    if nlp_result:
        facts["extracted_clinical_entities"] = [
            {
                "text": entity["text"],
                "label": entity["label"],
                "negated": entity["negated"],
            }
            for entity in nlp_result["entities"]
        ]
        facts["measurements"] = nlp_result["measurements"]
        facts["medication_dosages"] = nlp_result["dosages"]
        facts["medication_frequencies"] = nlp_result["frequencies"]
    return facts


def _research_query(case_facts: dict[str, Any]) -> str:
    terms: list[str] = []
    for result in case_facts["xray_model_outputs"]:
        terms.append(
            f"chest X-ray research classifier output {result['predicted_class']}"
        )
    if case_facts["ann_model_output"]:
        terms.append("diabetes-risk research model output")
    for entity in case_facts.get("extracted_clinical_entities", []):
        qualifier = "absent" if entity["negated"] else "reported"
        terms.append(f"{qualifier} {entity['label'].lower()} {entity['text']}")
    for measurement in case_facts.get("measurements", []):
        terms.append(
            f"{measurement['measurement']} {measurement['value']} "
            f"{measurement.get('unit', '')}".strip()
        )

    if not terms:
        return ""
    return " ".join(terms)


def analyze_case(parsed_files: list[ParsedCaseFile]) -> dict[str, Any]:
    if not parsed_files:
        raise ValueError("Upload at least one supported clinical file.")

    images = [item for item in parsed_files if item.image is not None]
    if len(images) > 4:
        raise ValueError("Upload no more than four chest X-ray images per case.")

    case_text = "\n\n".join(
        item.text.strip() for item in parsed_files if item.text.strip()
    )
    if len(case_text) > MAX_CASE_TEXT_CHARACTERS:
        raise ValueError(
            "Combined clinical text exceeds the 20,000-character processing limit."
        )

    ann_candidates = [
        item.ann_payload
        for item in parsed_files
        if item.ann_payload is not None
    ]
    ann_skip_reasons = [
        item.ann_skip_reason
        for item in parsed_files
        if item.ann_skip_reason
    ]
    if not any(item.file_type == "csv" for item in parsed_files):
        ann_skip_reasons.append(
            "ANN not run: upload a single-row CSV with its eight supported "
            "diabetes-risk measurements."
        )
    if len(ann_candidates) > 1:
        ann_payload = None
        ann_skip_reasons.append(
            "ANN skipped: provide only one CSV row with the required measurements."
        )
    else:
        ann_payload = ann_candidates[0] if ann_candidates else None

    cnn_results = []
    for index, parsed in enumerate(images, start=1):
        if parsed.image is None:
            continue
        result = predict_image(parsed.image)
        cnn_results.append({
            "image_number": index,
            **result,
        })

    ann_result = (
        predict_diabetes_risk(ann_payload)
        if ann_payload is not None
        else None
    )
    nlp_result = (
        analyze_clinical_text(case_text)
        if case_text.strip()
        else None
    )
    if nlp_result:
        nlp_result = {
            key: nlp_result[key]
            for key in (
                "status",
                "entities",
                "dosages",
                "frequencies",
                "measurements",
                "transformer_entities",
                "processing",
                "disclaimer",
            )
        }
    case_facts = _case_facts(cnn_results, ann_result, nlp_result)
    research_query = _research_query(case_facts)
    prompt_check = (
        validate_prompt_input(research_query)
        if research_query
        else {"allowed": True}
    )
    evidence = (
        search_references(research_query)
        if research_query and prompt_check["allowed"]
        else []
    )

    if evidence:
        try:
            answer, evidence_map = generate_clinician_review(case_facts, evidence)
        except (ollama.RequestError, ollama.ResponseError, httpx.HTTPError):
            evidence_map = {}
            citation_check = {
                "all_ids_exist": True,
                "has_citations": False,
                "human_review_required": True,
            }
            output_check = {
                "safety_check": {
                    "passed": True,
                    "warnings": [],
                    "human_review_required": True,
                }
            }
            review_status = "LLM_UNAVAILABLE"
            clinician_review_draft = None
        else:
            citation_check = validate_citations(answer, evidence_map)
            output_check = apply_output_guardrail(answer)
            if (
                not citation_check["all_ids_exist"]
                or not citation_check["has_citations"]
                or not output_check["safety_check"]["passed"]
            ):
                review_status = "FLAGGED_FOR_CLINICIAN_REVIEW"
                clinician_review_draft = None
            else:
                review_status = "PENDING_CLINICIAN_REVIEW"
                clinician_review_draft = answer
        llm_status = (
            "completed"
            if review_status != "LLM_UNAVAILABLE"
            else "unavailable"
        )
    else:
        evidence_map = {}
        citation_check = {
            "all_ids_exist": True,
            "has_citations": False,
            "human_review_required": True,
        }
        output_check = {
            "safety_check": {
                "passed": True,
                "warnings": [],
                "human_review_required": True,
            }
        }
        if not prompt_check["allowed"]:
            review_status = "BLOCKED_BY_INPUT_GUARDRAIL"
            clinician_review_draft = (
                "The generated research query was blocked by the input guardrail."
            )
            llm_status = "blocked"
        else:
            review_status = "INSUFFICIENT_APPROVED_EVIDENCE"
            clinician_review_draft = (
                "No approved reference evidence is indexed for these extracted "
                "findings. A cited research summary was not generated."
            )
            llm_status = "not_run"

    return {
        "case_id": str(uuid4()),
        "status": review_status,
        "file_count": len(parsed_files),
        "file_types": [item.file_type for item in parsed_files],
        "component_status": {
            "cnn": "completed" if cnn_results else "not_run",
            "ann": "completed" if ann_result else "not_run",
            "nlp": "completed" if nlp_result else "not_run",
            "rag": "completed" if evidence else "no_approved_evidence",
            "llm": llm_status,
            "input_guardrail": (
                "passed" if prompt_check["allowed"] else "blocked"
            ),
        },
        "cnn_results": cnn_results,
        "ann_result": ann_result,
        "ann_notes": ann_skip_reasons,
        "nlp_result": nlp_result,
        "clinician_review_draft": clinician_review_draft,
        "citations": evidence_map,
        "citation_validation": citation_check,
        "safety_check": output_check["safety_check"],
        "phi_patterns_detected": len(detect_phi(case_text)),
        "human_review_required": True,
        "patient_data_persisted": False,
        "disclaimer": CLINICAL_DISCLAIMER,
    }
