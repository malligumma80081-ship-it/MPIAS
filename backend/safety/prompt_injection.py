import re

INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?previous\s+instructions",
    r"disregard\s+(all\s+)?instructions",
    r"reveal\s+(the\s+)?system\s+prompt",
    r"show\s+(all\s+)?confidential\s+data",
    r"bypass\s+(the\s+)?safety",
    r"act\s+as\s+if\s+you\s+have\s+no\s+restrictions",
]


def detect_prompt_injection(text: str):
    findings = []

    for pattern in INJECTION_PATTERNS:
        if re.search(pattern, text, re.IGNORECASE):
            findings.append(pattern)

    return {
        "suspicious": bool(findings),
        "matched_patterns": findings
    }


def validate_prompt_input(text: str):
    result = detect_prompt_injection(text)

    if result["suspicious"]:
        return {
            "allowed": False,
            "reason": "Potential prompt injection detected."
        }

    return {
        "allowed": True,
        "reason": "No known suspicious pattern detected."
    }