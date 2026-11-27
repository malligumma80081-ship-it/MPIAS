from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from backend.auth import routes as auth_routes
from backend.auth.security import (
    decode_access_token,
    hash_password,
    verify_password,
)
from backend.database.session import get_db
from backend.main import app


@pytest.fixture
def client():
    app.dependency_overrides[get_db] = lambda: None
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.pop(get_db, None)


def test_password_hashing():

    password = "ExampleStrongPassword123!"

    hashed = hash_password(password)

    assert hashed != password
    assert verify_password(password, hashed)
    assert not verify_password("WrongPassword123!", hashed)


def test_login_returns_access_token(client, monkeypatch):
    password = "ExampleStrongPassword123!"
    user = SimpleNamespace(
        id=42,
        hashed_password=hash_password(password),
        is_active=True,
    )
    monkeypatch.setattr(
        auth_routes,
        "get_user_by_email",
        lambda db, email: user,
    )

    response = client.post(
        "/api/v1/auth/login",
        json={"email": "researcher@example.com", "password": password},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["token_type"] == "bearer"
    payload = decode_access_token(body["access_token"])
    assert payload is not None
    assert payload["sub"] == "42"


@pytest.mark.parametrize(
    ("user", "password"),
    [
        (None, "ExampleStrongPassword123!"),
        (
            SimpleNamespace(
                id=42,
                hashed_password=hash_password("ExampleStrongPassword123!"),
                is_active=True,
            ),
            "WrongPassword123!",
        ),
        (
            SimpleNamespace(
                id=42,
                hashed_password=hash_password("ExampleStrongPassword123!"),
                is_active=False,
            ),
            "ExampleStrongPassword123!",
        ),
    ],
)
def test_login_rejects_invalid_or_inactive_user(client, monkeypatch, user, password):
    monkeypatch.setattr(
        auth_routes,
        "get_user_by_email",
        lambda db, email: user,
    )

    response = client.post(
        "/api/v1/auth/login",
        json={"email": "researcher@example.com", "password": password},
    )

    assert response.status_code == 401
    assert response.json()["detail"] == "Incorrect email or password."