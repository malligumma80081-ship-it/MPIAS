import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import backend.nlp.extraction.medical_ner
from backend.nlp.extraction.dosage_extractor import (
    extract_dosages,
    extract_frequencies,
    extract_measurements,
)
from backend.services.nlp_service import (
    analyze_clinical_text,
)


def test_symptom_extraction():

    result = backend.nlp.extraction.medical_ner.extract_entities(
        "Patient reports fever and cough."
    )

    texts = [
        item["text"].lower()
        for item in result
    ]

    assert "fever" in texts

    assert "cough" in texts


def test_disease_extraction():

    result = backend.nlp.extraction.medical_ner.extract_entities(
        "Patient has diabetes."
    )

    assert any(
        item["label"] == "DISEASE"
        for item in result
    )


def test_negation_detection():

    result = backend.nlp.extraction.medical_ner.extract_entities(
        "Patient reports no fever."
    )

    fever = next(
        item
        for item in result
        if item["text"].lower() == "fever"
    )

    assert fever["negated"] is True


def test_negation_scope_does_not_spread_past_contrast():
    result = backend.nlp.extraction.medical_ner.extract_entities(
        "Patient denies fever but reports cough."
    )
    entities = {item["text"].lower(): item for item in result}

    assert entities["fever"]["negated"] is True
    assert entities["cough"]["negated"] is False


def test_dosage_extraction():

    result = extract_dosages(
        "Metformin 500 mg."
    )

    assert result[0]["value"] == 500

    assert result[0]["unit"] == "mg"


def test_frequency_extraction():

    result = extract_frequencies(
        "Medication taken twice daily."
    )

    assert result[0]["frequency"] == "twice_daily"


def test_measurement_extraction():

    result = extract_measurements(
        "Glucose is 160 mg/dL."
    )

    assert result[0]["measurement"] == "glucose"

    assert result[0]["value"] == 160


def test_empty_text_rejected():

    try:

        analyze_clinical_text("")

        assert False, "Expected ValueError"

    except ValueError:

        assert True
