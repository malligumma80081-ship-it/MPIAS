
from fastapi.testclient import TestClient

from backend.main import app

client = TestClient(app)

def test_root_endpoint():

    response = client.get("/")

    assert response.status_code == 200

    data = response.json()

    assert data["version"] == "1.0.0"

    assert "MPIAS" in data["message"]

def test_health_endpoint():

    response = client.get("/api/v1/health")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "healthy"

    assert data["database"] == "not_checked"

    assert data["environment"] == "development"