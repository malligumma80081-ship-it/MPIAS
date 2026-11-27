
from fastapi.testclient import TestClient

from backend.main import app

client = TestClient(app)


def test_nlp_endpoint():

    response = client.post(
        "/api/v1/nlp/analyze",
        json={
            "text": (
                "Patient reports fever "
                "and cough."
            ),
            "use_transformer": False,
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "completed"

    assert len(data["entities"]) >= 2


def test_nlp_rejects_empty_text():

    response = client.post(
        "/api/v1/nlp/analyze",
        json={
            "text": "",
            "use_transformer": False,
        },
    )

    assert response.status_code == 422


def test_nlp_rejects_extra_fields():

    response = client.post(
        "/api/v1/nlp/analyze",
        json={
            "text": "Patient reports fever.",
            "use_transformer": False,
            "unknown": True,
        },
    )

    assert response.status_code == 422
