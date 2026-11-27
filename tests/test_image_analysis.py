
from fastapi.testclient import TestClient

from backend.main import app

client = TestClient(app)

def test_rejects_unsupported_file_type():

    response = client.post(
        "/api/v1/image/analyze",
        files={
            "file": (
                "test.txt",
                b"not an image",
                "text/plain",
            )
        },
    )

    assert response.status_code == 415

def test_rejects_invalid_image():

    response = client.post(
        "/api/v1/image/analyze",
        files={
            "file": (
                "invalid.jpg",
                b"invalid image data",
                "image/jpeg",
            )
        },
    )

    assert response.status_code == 400

def test_rejects_empty_image():

    response = client.post(
        "/api/v1/image/analyze",
        files={
            "file": (
                "empty.jpg",
                b"",
                "image/jpeg",
            )
        },
    )

    assert response.status_code == 400