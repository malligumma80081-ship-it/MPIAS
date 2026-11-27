
import re

from backend.nlp.preprocessing.text_cleaner import (
    clean_text,
)

MEDICAL_TERMS = {

    "SYMPTOM": [
        "fever",
        "cough",
        "headache",
        "nausea",
        "vomiting",
        "fatigue",
        "dizziness",
        "chest pain",
        "shortness of breath",
        "sore throat",
    ],

    "DISEASE": [
        "diabetes",
        "hypertension",
        "asthma",
        "pneumonia",
        "anemia",
    ],

    "MEDICATION": [
        "metformin",
        "paracetamol",
        "ibuprofen",
        "amoxicillin",
        "insulin",
    ],
}

NEGATION_PATTERN = re.compile(
    r"\b(?:no|not|denies?|denied|without|negative for)(?:\W+\w+){0,3}\W*$",
    re.IGNORECASE,
)


def extract_entities(text: str):

    text = clean_text(text)

    entities = []

    for entity_type, terms in MEDICAL_TERMS.items():

        for term in terms:

            pattern = (
                r"(?<!\w)"
                + re.escape(term)
                + r"(?!\w)"
            )

            for match in re.finditer(
                pattern,
                text,
                flags=re.IGNORECASE,
            ):
                sentence_start = max(
                    text.rfind(".", 0, match.start()),
                    text.rfind("!", 0, match.start()),
                    text.rfind("?", 0, match.start()),
                ) + 1
                context_start = max(
                    sentence_start,
                    match.start() - 48,
                )
                context = text[context_start:match.start()]
                context = re.split(
                    r"\b(?:but|however|although|except)\b",
                    context,
                    flags=re.IGNORECASE,
                )[-1]
                negated = re.search(NEGATION_PATTERN, context) is not None

                entities.append({

                    "text": match.group(0),

                    "label": entity_type,

                    "start": match.start(),

                    "end": match.end(),

                    "source": "rule_based",

                    "negated": negated,

                })

    entities.sort(
        key=lambda entity: entity["start"]
    )

    return entities
