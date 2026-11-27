from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.api import cases as cases_api
from backend.auth.dependencies import get_current_user
from backend.main import app
from backend.rag import case_references
from backend.services import case_analysis
from backend.services.case_documents import ParsedCaseFile


def test_case_analysis_connects_models_nlp_and_evidence(monkeypatch):
    image = Image.new("RGB", (224, 224), "white")
    parsed_files = [
        ParsedCaseFile(file_type="image", image=image),
        ParsedCaseFile(
            file_type="csv",
            text="synthetic row",
            ann_payload={
                "pregnancies": 1,
                "glucose": 120,
                "blood_pressure": 70,
                "skin_thickness": 20,
                "insulin": 80,
                "bmi": 25,
                "diabetes_pedigree_function": 0.5,
                "age": 35,
            },
        ),
        ParsedCaseFile(
            file_type="text",
            text="Patient ExampleName reports no fever.",
        ),
    ]
    monkeypatch.setattr(
        case_analysis,
        "predict_image",
        lambda _: {"predicted_class": "NORMAL", "class_scores": {}},
    )
    monkeypatch.setattr(
        case_analysis,
        "predict_diabetes_risk",
        lambda _: {"predicted_class": 0},
    )
    monkeypatch.setattr(
        case_analysis,
        "analyze_clinical_text",
        lambda _: {
            "status": "completed",
            "entities": [
                {
                    "text": "fever",
                    "label": "SYMPTOM",
                    "negated": True,
                }
            ],
            "dosages": [],
            "frequencies": [],
            "measurements": [],
            "transformer_entities": [],
            "processing": {},
            "disclaimer": "review",
            "tokens": ["ExampleName"],
            "sentences": ["ExampleName reports no fever."],
        },
    )
    captured_queries = []
    monkeypatch.setattr(
        case_analysis,
        "search_references",
        lambda query: captured_queries.append(query) or [],
    )

    result = case_analysis.analyze_case(parsed_files)

    assert result["component_status"]["cnn"] == "completed"
    assert result["component_status"]["ann"] == "completed"
    assert result["component_status"]["nlp"] == "completed"
    assert result["component_status"]["rag"] == "no_approved_evidence"
    assert result["patient_data_persisted"] is False
    assert "ExampleName" not in captured_queries[0]
    assert "tokens" not in result["nlp_result"]
    assert result["human_review_required"] is True


def test_case_analysis_withholds_unsafe_generated_advice(monkeypatch):
    monkeypatch.setattr(
        case_analysis,
        "analyze_clinical_text",
        lambda _: {
            "status": "completed",
            "entities": [
                {
                    "text": "cough",
                    "label": "SYMPTOM",
                    "negated": False,
                }
            ],
            "dosages": [],
            "frequencies": [],
            "measurements": [],
            "transformer_entities": [],
            "processing": {},
            "disclaimer": "review",
        },
    )
    monkeypatch.setattr(
        case_analysis,
        "search_references",
        lambda _: [
            {
                "text": "Reference excerpt.",
                "metadata": {
                    "title": "Approved reference",
                    "page": 1,
                    "reference_id": "ref-1",
                },
            }
        ],
    )
    monkeypatch.setattr(
        case_analysis,
        "generate_clinician_review",
        lambda *_: ("Start treatment with medication [E1].", {"E1": {}}),
    )

    result = case_analysis.analyze_case(
        [ParsedCaseFile(file_type="text", text="Patient reports cough.")]
    )

    assert result["status"] == "FLAGGED_FOR_CLINICIAN_REVIEW"
    assert result["clinician_review_draft"] is None
    assert result["safety_check"]["passed"] is False


def test_case_references_use_an_isolated_collection(monkeypatch, tmp_path):
    monkeypatch.setattr(case_references, "VECTOR_DB_PATH", tmp_path)
    monkeypatch.setattr(
        case_references,
        "generate_embeddings",
        lambda texts: [[1.0, 0.0] for _ in texts],
    )

    indexed = case_references.index_reference(
        "Approved synthetic reference",
        [{"page": 3, "text": "Synthetic approved chest imaging evidence."}],
    )
    results = case_references.search_references("chest imaging evidence")

    assert case_references.COLLECTION_NAME == "clinician_review_references"
    assert indexed["chunks_indexed"] == 1
    assert results[0]["metadata"]["title"] == "Approved synthetic reference"
    assert results[0]["metadata"]["page"] == 3


def test_reindexing_reference_removes_obsolete_chunks(monkeypatch, tmp_path):
    monkeypatch.setattr(case_references, "VECTOR_DB_PATH", tmp_path)
    monkeypatch.setattr(
        case_references,
        "generate_embeddings",
        lambda texts: [[1.0, 0.0] for _ in texts],
    )

    reference_id = "synthetic-reference-id"
    case_references.index_reference(
        "Original title",
        [
            {"page": 1, "text": "First old evidence."},
            {"page": 2, "text": "Second old evidence."},
        ],
        reference_id=reference_id,
    )
    updated = case_references.index_reference(
        "Updated title",
        [{"page": 1, "text": "Replacement evidence only."}],
        reference_id=reference_id,
    )
    stored = case_references._collection().get(
        where={"reference_id": reference_id},
        include=["documents", "metadatas"],
    )

    assert updated["chunks_indexed"] == 1
    assert len(stored["ids"]) == 1
    assert stored["documents"] == ["Replacement evidence only."]


@pytest.fixture
def authenticated_client(monkeypatch):
    app.dependency_overrides[get_current_user] = lambda: SimpleNamespace(id=7)
    monkeypatch.setattr(cases_api, "record_audit_event", lambda **_: None)
    try:
        with TestClient(app) as client:
            yield client
    finally:
        app.dependency_overrides.pop(get_current_user, None)


def test_case_analysis_requires_authentication():
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/cases/analyze",
            files=[("files", ("history.txt", b"cough", "text/plain"))],
        )

    assert response.status_code == 401


def test_case_analysis_endpoint_parses_upload_and_returns_case_result(
    authenticated_client,
    monkeypatch,
):
    monkeypatch.setattr(
        cases_api,
        "analyze_case",
        lambda parsed: {
            "case_id": "test-case",
            "status": "INSUFFICIENT_APPROVED_EVIDENCE",
            "file_count": len(parsed),
            "file_types": [item.file_type for item in parsed],
        },
    )

    response = authenticated_client.post(
        "/api/v1/cases/analyze",
        files=[("files", ("history.txt", b"Patient reports cough.", "text/plain"))],
    )

    assert response.status_code == 200
    assert response.json()["file_types"] == ["text"]


def test_only_admins_can_index_research_references():
    app.dependency_overrides[get_current_user] = lambda: SimpleNamespace(
        id=7,
        role="researcher",
    )
    try:
        with TestClient(app) as client:
            response = client.post(
                "/api/v1/cases/references",
                data={"title": "Synthetic reference"},
                files={
                    "file": (
                        "reference.pdf",
                        b"%PDF-1.4",
                        "application/pdf",
                    )
                },
            )
    finally:
        app.dependency_overrides.pop(get_current_user, None)

    assert response.status_code == 403
