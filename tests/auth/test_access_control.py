from collections.abc import Iterator
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend.api import safety as safety_api
from backend.auth.dependencies import get_current_user
from backend.auth.security import create_access_token
from backend.database.base import Base
from backend.database.models.record import PredictionRecord
from backend.database.models.user import User
from backend.database.session import get_db
from backend.main import app


@pytest.fixture
def api_client() -> Iterator[tuple[TestClient, sessionmaker]]:
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    test_session = sessionmaker(bind=engine, autoflush=False, autocommit=False)

    def override_get_db():
        db = test_session()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    try:
        client_ip = f"198.51.100.{uuid4().int % 254 + 1}"
        with TestClient(app, client=(client_ip, 50000)) as client:
            yield client, test_session
    finally:
        app.dependency_overrides.pop(get_db, None)
        engine.dispose()


def register_user(client: TestClient, email: str, password: str = "StrongPassword123!") -> None:
    response = client.post(
        "/api/v1/auth/register",
        json={
            "email": email,
            "full_name": "Synthetic User",
            "password": password,
        },
    )
    assert response.status_code == 201


def create_user(session_factory: sessionmaker, email: str, role: str = "researcher") -> int:
    with session_factory() as db:
        user = User(
            email=email,
            full_name="Synthetic User",
            hashed_password="not-used-in-this-test",
            role=role,
        )
        db.add(user)
        db.commit()
        db.refresh(user)
        return user.id


def test_register_rejects_duplicate_email(api_client):
    client, _ = api_client
    register_user(client, "researcher@example.com")

    response = client.post(
        "/api/v1/auth/register",
        json={
            "email": "researcher@example.com",
            "full_name": "Another User",
            "password": "AnotherStrongPassword123!",
        },
    )

    assert response.status_code == 409


def test_registration_cannot_assign_admin_role(api_client):
    client, _ = api_client

    response = client.post(
        "/api/v1/auth/register",
        json={
            "email": "newuser@example.com",
            "full_name": "New User",
            "password": "StrongPassword123!",
            "role": "admin",
        },
    )

    assert response.status_code == 201
    assert response.json()["role"] == "researcher"


def test_login_rejects_incorrect_password(api_client):
    client, _ = api_client
    register_user(client, "researcher@example.com")

    response = client.post(
        "/api/v1/auth/login",
        json={
            "email": "researcher@example.com",
            "password": "IncorrectPassword123!",
        },
    )

    assert response.status_code == 401


def test_profile_requires_bearer_token(api_client):
    client, _ = api_client

    response = client.get("/api/v1/auth/me")

    assert response.status_code == 401


def test_openapi_defines_http_bearer_authentication(api_client):
    client, _ = api_client

    schema = client.get("/openapi.json").json()

    assert schema["components"]["securitySchemes"]["HTTPBearer"]["scheme"] == "bearer"
    assert {"HTTPBearer": []} in schema["paths"]["/api/v1/auth/me"]["get"]["security"]


def test_profile_accepts_valid_bearer_token(api_client):
    client, _ = api_client
    register_user(client, "researcher@example.com")
    login_response = client.post(
        "/api/v1/auth/login",
        json={
            "email": "researcher@example.com",
            "password": "StrongPassword123!",
        },
    )

    response = client.get(
        "/api/v1/auth/me",
        headers={"Authorization": f"Bearer {login_response.json()['access_token']}"},
    )

    assert login_response.status_code == 200
    assert response.status_code == 200
    assert response.json()["email"] == "researcher@example.com"


def test_history_is_limited_to_authenticated_user(api_client):
    client, session_factory = api_client
    first_user_id = create_user(session_factory, "first@example.com")
    second_user_id = create_user(session_factory, "second@example.com")
    with session_factory() as db:
        db.add_all(
            [
                PredictionRecord(
                    user_id=first_user_id,
                    module="ann",
                    model_version="test",
                    status="success",
                    result_metadata={},
                ),
                PredictionRecord(
                    user_id=second_user_id,
                    module="cnn",
                    model_version="test",
                    status="success",
                    result_metadata={},
                ),
            ]
        )
        db.commit()

    first_response = client.get(
        "/api/v1/history/predictions",
        headers={"Authorization": f"Bearer {create_access_token(first_user_id)}"},
    )
    second_response = client.get(
        "/api/v1/history/predictions",
        headers={"Authorization": f"Bearer {create_access_token(second_user_id)}"},
    )

    assert first_response.status_code == 200
    assert second_response.status_code == 200
    assert len(first_response.json()) == 1
    assert first_response.json()[0]["module"] == "ann"
    assert len(second_response.json()) == 1
    assert second_response.json()[0]["module"] == "cnn"


def test_researcher_cannot_access_admin_dashboard(api_client):
    client, session_factory = api_client
    researcher_id = create_user(session_factory, "researcher@example.com")

    response = client.get(
        "/api/v1/admin/dashboard",
        headers={"Authorization": f"Bearer {create_access_token(researcher_id)}"},
    )

    assert response.status_code == 403


def test_admin_can_access_admin_dashboard(api_client):
    client, session_factory = api_client
    admin_id = create_user(session_factory, "admin@example.com", role="admin")

    response = client.get(
        "/api/v1/admin/dashboard",
        headers={"Authorization": f"Bearer {create_access_token(admin_id)}"},
    )

    assert response.status_code == 200
    assert response.json()["admin_id"] == admin_id


def test_reviewer_role_controls_review_queue(api_client, monkeypatch):
    client, session_factory = api_client
    researcher_id = create_user(session_factory, "researcher@example.com")
    reviewer_id = create_user(session_factory, "reviewer@example.com", role="reviewer")
    monkeypatch.setattr(safety_api, "list_reviews", lambda limit: [])

    researcher_response = client.get(
        "/api/v1/safety/reviews",
        headers={"Authorization": f"Bearer {create_access_token(researcher_id)}"},
    )
    reviewer_response = client.get(
        "/api/v1/safety/reviews",
        headers={"Authorization": f"Bearer {create_access_token(reviewer_id)}"},
    )

    assert researcher_response.status_code == 403
    assert reviewer_response.status_code == 200


def test_document_upload_rejects_non_pdf_and_oversized_pdf(api_client):
    client, _ = api_client
    app.dependency_overrides[get_current_user] = lambda: SimpleNamespace(id=1)
    try:
        unsupported = client.post(
            "/api/v1/documents/upload",
            files={"file": ("notes.txt", b"not a pdf", "text/plain")},
        )
        oversized = client.post(
            "/api/v1/documents/upload",
            files={
                "file": (
                    "large.pdf",
                    b"%PDF-" + b"0" * (5 * 1024 * 1024),
                    "application/pdf",
                )
            },
        )
    finally:
        app.dependency_overrides.pop(get_current_user, None)

    assert unsupported.status_code == 415
    assert oversized.status_code == 413


def test_login_rate_limit_after_five_attempts(api_client):
    _, _ = api_client
    with TestClient(app, client=("198.51.100.77", 53111)) as isolated_client:
        responses = [
            isolated_client.post(
                "/api/v1/auth/login",
                json={
                    "email": "unknown@example.com",
                    "password": "WrongPassword123!",
                },
            )
            for _ in range(6)
        ]

    assert [response.status_code for response in responses[:5]] == [401] * 5
    assert responses[5].status_code == 429
