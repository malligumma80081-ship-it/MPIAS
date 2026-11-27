import re

PATTERNS = {
    "EMAIL": re.compile(
        r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
    ),

    "PHONE": re.compile(
        r"(?<!\w)(?:\+91[-\s]?)?[6-9]\d{9}(?!\w)"
    ),

    "DATE": re.compile(
        r"\b\d{1,2}[-/]\d{1,2}[-/]\d{2,4}\b"
    ),

    "MRN": re.compile(
        r"\b(?:MRN|Medical Record Number)\s*[:#-]?\s*[A-Z0-9-]+\b",
        re.IGNORECASE
    )
}


def detect_phi(text: str):
    findings = []

    for label, pattern in PATTERNS.items():
        for match in pattern.finditer(text):
            findings.append({
                "type": label,
                "start": match.start(),
                "end": match.end()
            })

    return findings


def redact_phi(text: str):
    redacted_text = text

    for label, pattern in PATTERNS.items():
        redacted_text = pattern.sub(
            f"[REDACTED_{label}]",
            redacted_text
        )

    return redacted_text