import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.nlp.extraction.dosage_extractor import (
    extract_dosages,
    extract_frequencies,
    extract_measurements,
)
from backend.nlp.extraction.medical_ner import (
    extract_entities,
)
from backend.nlp.preprocessing.text_cleaner import (
    clean_text,
    split_sentences,
)
from backend.nlp.preprocessing.tokenizer import (
    tokenize_text,
)


def analyze_clinical_text(
    text: str,
    use_transformer: bool = False,
):

    cleaned_text = clean_text(text)

    if not cleaned_text:

        raise ValueError(
            "Clinical text cannot be empty."
        )

    # Basic NLP
    sentences = split_sentences(
        cleaned_text
    )

    tokens = tokenize_text(
        cleaned_text
    )

    # Rule-based entity extraction
    entities = extract_entities(
        cleaned_text
    )

    # Dosage and frequency
    dosages = extract_dosages(
        cleaned_text
    )

    frequencies = extract_frequencies(
        cleaned_text
    )

    measurements = extract_measurements(
        cleaned_text
    )

    transformer_entities = []

    if use_transformer:

        from backend.nlp.transformers.biomedical_ner import (
            extract_biomedical_entities,
        )

        transformer_entities = (
            extract_biomedical_entities(
                cleaned_text
            )
        )

    return {

        "status": "completed",

        "sentences": sentences,

        "tokens": tokens,

        "entities": entities,

        "dosages": dosages,

        "frequencies": frequencies,

        "measurements": measurements,

        "transformer_entities": transformer_entities,

        "processing": {
            "rule_based_ner": True,
            "transformer_ner": use_transformer,
        },

        "disclaimer": (
            "Automated research text extraction. "
            "Results may be incomplete or incorrect "
            "and require qualified human review."
        ),
    }
