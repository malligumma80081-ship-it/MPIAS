
import re

from backend.nlp.extraction.medical_ner import extract_entities

DOSAGE_PATTERN = re.compile(
    r"\b(\d+(?:\.\d+)?)\s*"
    r"(mg|mcg|g|ml|units|iu|%)\b",
    re.IGNORECASE,
)


FREQUENCY_PATTERNS = {

    "twice_daily": r"\b(twice daily|two times daily|bid)\b",

    "once_daily": r"\b(once daily|once a day|od)\b",

    "three_times_daily": r"\b(three times daily|tid)\b",

    "four_times_daily": r"\b(four times daily|qid)\b",

    "every_six_hours": r"\b(every six hours|q6h)\b",

    "every_eight_hours": r"\b(every eight hours|q8h)\b",

    "as_needed": r"\b(as needed|prn)\b",
}


MEASUREMENT_PATTERN = re.compile(
    r"\b("
    r"glucose|blood pressure|"
    r"temperature|cholesterol|"
    r"hemoglobin|bmi"
    r")\s*(?:is|of|:|=)?\s*"
    r"(\d+(?:\.\d+)?)\s*"
    r"(mg/dl|mmhg|c|%|kg/m2)?",
    re.IGNORECASE,
)


def extract_dosages(text: str):

    results = []

    for match in DOSAGE_PATTERN.finditer(text):

        results.append({

            "value": float(match.group(1)),

            "unit": match.group(2).lower(),

            "start": match.start(),

            "end": match.end(),

            "source": "rule_based",

        })

    return results


def extract_frequencies(text: str):

    results = []

    for name, pattern in FREQUENCY_PATTERNS.items():

        for match in re.finditer(
            pattern,
            text,
            flags=re.IGNORECASE,
        ):

            results.append({

                "frequency": name,

                "matched_text": match.group(0),

                "start": match.start(),

                "end": match.end(),

            })

    return results


def extract_measurements(text: str):

    results = []

    for match in MEASUREMENT_PATTERN.finditer(text):

        results.append({

            "measurement": match.group(1).lower(),

            "value": float(match.group(2)),

            "unit": match.group(3),

            "start": match.start(),

            "end": match.end(),

        })

    return results

NEGATION_TERMS = {
    "no",
    "not",
    "denies",
    "without",
    "negative",
    "absent",
    "never",
}


def detect_negation(text: str, entity: dict):

    start = entity["start"]

    sentence_start = max(
        text.rfind(".", 0, start),
        text.rfind("!", 0, start),
        text.rfind("?", 0, start),
    ) + 1

    context = text[sentence_start:start]

    words = context.lower().split()

    recent_words = words[-5:]

    is_negated = any(
        word.strip(",;:") in NEGATION_TERMS
        for word in recent_words
    )

    return {
        **entity,
        "negated": is_negated,
    }


def extract_entities_with_context(text: str):

    entities = extract_entities(text)

    return [
        detect_negation(text, entity)
        for entity in entities
    ]
