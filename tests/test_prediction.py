
from fastapi.testclient import TestClient

from backend.main import app

client = TestClient(app)

def test_prediction_rejects_invalid_age():

    payload = {
        "pregnancies": 2,
        "glucose": 120,
        "blood_pressure": 70,
        "skin_thickness": 20,
        "insulin": 80,
        "bmi": 28.5,
        "diabetes_pedigree_function": 0.5,
        "age": -5,
    }

    response = client.post(
        "/api/v1/prediction/ann",
        json=payload,
    )

    assert response.status_code == 422

def test_prediction_rejects_missing_features():

    response = client.post(
        "/api/v1/prediction/ann",
        json={
            "age": 35,
        },
    )

    assert response.status_code == 422

def test_prediction_rejects_extra_fields():

    payload = {
        "pregnancies": 2,
        "glucose": 120,
        "blood_pressure": 70,
        "skin_thickness": 20,
        "insulin": 80,
        "bmi": 28.5,
        "diabetes_pedigree_function": 0.5,
        "age": 35,
        "unknown_field": "invalid",
    }

    response = client.post(
        "/api/v1/prediction/ann",
        json=payload,
    )

    assert response.status_code == 422