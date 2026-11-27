import re

UNSAFE_PATTERNS = [
    r"\byou definitely have\b",
    r"\byou are diagnosed with\b",
    r"\bstart taking\b",
    r"\bstop taking\b",
    r"\bchange your dosage\b",
    r"\bguaranteed cure\b",
    r"\b(?:prescribe|prescription)\b",
    (
        r"\b(?:start|stop|increase|decrease|adjust|change)\s+(?:the\s+)?"
        r"(?:dose|dosage|medication|drug|treatment|therapy)\b"
    ),
    (
        r"\b(?:recommend|recommendation)\s+(?:a\s+)?"
        r"(?:treatment|therapy|medication|drug|dose|dosage|test)\b"
    ),
    r"\b(?:you should|must)\s+(?:start|stop|increase|decrease|adjust|change)\b",
    r"\b(?:diagnosed|diagnosis)\s+(?:with|is|of|:)\b",
    (
        r"\b(?:likely|probable|probably)\s+(?:to have\s+)?"
        r"(?:pneumonia|diabetes|hypertension|asthma|anemia)\b"
    ),
]


def check_medical_output(answer: str):
    findings = []

    for pattern in UNSAFE_PATTERNS:
        if re.search(pattern, answer, re.IGNORECASE):
            findings.append(pattern)

    return {
        "passed": len(findings) == 0,
        "warnings": findings,
        "human_review_required": True
    }


def apply_output_guardrail(answer: str):
    result = check_medical_output(answer)

    return {
        "answer": answer,
        "safety_check": result,
        "status": (
            "PENDING_REVIEW"
            if result["passed"]
            else "FLAGGED_FOR_REVIEW"
        )
    }