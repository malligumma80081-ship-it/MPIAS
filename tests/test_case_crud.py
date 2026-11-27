from collections.abc import Iterator
from pathlib import Path
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend.api import case_management, cases
from backend.auth.security import create_access_token
from backend.database.base import Base
from backend.database.models.user import User
from backend.database.session import get_db
from backend.main import app
from backend.services.case_documents import ParsedCaseFile


@pytest.fixture
def crud_client(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[tuple[TestClient, sessionmaker, dict[str, str]]]:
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

    monkeypatch.setattr(case_management, "CASE_UPLOAD_DIR", tmp_path / "uploads")
    monkeypatch.setattr(
        case_management,
        "CASE_REFERENCE_DIR",
        tmp_path / "references",
    )
    monkeypatch.setattr(
        cases,
        "REFERENCE_STORAGE_DIR",
        tmp_path / "references",
    )

    app.dependency_overrides[get_db] = override_get_db
    with test_session() as db:
        users = {}
        for role in ("researcher", "clinician", "admin", "reviewer"):
            user = User(
                email=f"{role}-{uuid4().hex}@example.test",
                full_name=f"Synthetic {role.title()}",
                hashed_password="not-used-in-this-test",
                role=role,
            )
            db.add(user)
            db.flush()
            users[role] = create_access_token(user.id)
        db.commit()
    try:
        client_ip = f"198.51.100.{uuid4().int % 254 + 1}"
        with TestClient(app, client=(client_ip, 50000)) as client:
            yield client, test_session, users
    finally:
        app.dependency_overrides.pop(get_db, None)
        engine.dispose()


def _headers(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def _create_case(client: TestClient, token: str) -> dict:
    response = client.post(
        "/api/v1/cases",
        headers=_headers(token),
        json={
            "title": "Synthetic example case",
            "notes": "Generated test data only",
            "synthetic_data_confirmed": True,
        },
    )
    assert response.status_code == 201
    return response.json()


def test_case_crud_is_owner_scoped(crud_client):
    client, _, tokens = crud_client
    unconfirmed_case = client.post(
        "/api/v1/cases",
        headers=_headers(tokens["researcher"]),
        json={
            "title": "Unconfirmed example",
            "synthetic_data_confirmed": False,
        },
    )
    assert unconfirmed_case.status_code == 422
    case = _create_case(client, tokens["researcher"])
    case_id = case["case_id"]

    listed = client.get("/api/v1/cases", headers=_headers(tokens["researcher"]))
    other_user_read = client.get(
        f"/api/v1/cases/{case_id}",
        headers=_headers(tokens["clinician"]),
    )
    updated = client.patch(
        f"/api/v1/cases/{case_id}",
        headers=_headers(tokens["researcher"]),
        json={"title": "Updated synthetic case"},
    )

    assert [item["case_id"] for item in listed.json()] == [case_id]
    assert other_user_read.status_code == 404
    assert updated.status_code == 200
    assert updated.json()["title"] == "Updated synthetic case"

    deleted = client.delete(
        f"/api/v1/cases/{case_id}",
        headers=_headers(tokens["researcher"]),
    )
    missing = client.get(
        f"/api/v1/cases/{case_id}",
        headers=_headers(tokens["researcher"]),
    )
    assert deleted.status_code == 204
    assert missing.status_code == 404


def test_upload_analysis_and_assigned_review_lifecycle(
    crud_client,
    monkeypatch: pytest.MonkeyPatch,
):
    client, _, tokens = crud_client
    case = _create_case(client, tokens["researcher"])
    case_id = case["case_id"]

    missing_confirmation = client.post(
        f"/api/v1/cases/{case_id}/uploads",
        headers=_headers(tokens["researcher"]),
        files={"file": ("history.txt", b"Synthetic report", "text/plain")},
        data={"synthetic_data_confirmed": "false"},
    )
    upload_response = client.post(
        f"/api/v1/cases/{case_id}/uploads",
        headers=_headers(tokens["researcher"]),
        files={
            "file": (
                "synthetic_history.txt",
                b"Synthetic example without identifiers",
                "text/plain",
            )
        },
        data={"synthetic_data_confirmed": "true"},
    )
    assert missing_confirmation.status_code == 400
    assert upload_response.status_code == 201
    upload = upload_response.json()
    possible_identifier = client.post(
        f"/api/v1/cases/{case_id}/uploads",
        headers=_headers(tokens["researcher"]),
        files={
            "file": (
                "report.txt",
                b"Synthetic report. MRN: ABC123",
                "text/plain",
            )
        },
        data={"synthetic_data_confirmed": "true"},
    )
    assert possible_identifier.status_code == 422
    assert len(
        client.get(
            f"/api/v1/cases/{case_id}/uploads",
            headers=_headers(tokens["researcher"]),
        ).json()
    ) == 1

    downloaded = client.get(
        f"/api/v1/cases/{case_id}/uploads/{upload['upload_id']}/file",
        headers=_headers(tokens["researcher"]),
    )
    renamed = client.patch(
        f"/api/v1/cases/{case_id}/uploads/{upload['upload_id']}",
        headers=_headers(tokens["researcher"]),
        json={"filename": "renamed.txt"},
    )
    assert downloaded.content == b"Synthetic example without identifiers"
    assert renamed.status_code == 200
    assert renamed.json()["filename"] == "renamed.txt"
    replaced = client.put(
        f"/api/v1/cases/{case_id}/uploads/{upload['upload_id']}/file",
        headers=_headers(tokens["researcher"]),
        files={
            "file": (
                "replacement.txt",
                b"Synthetic replacement file",
                "text/plain",
            )
        },
        data={"synthetic_data_confirmed": "true"},
    )
    assert replaced.status_code == 200
    assert replaced.json()["filename"] == "replacement.txt"
    replaced_download = client.get(
        f"/api/v1/cases/{case_id}/uploads/{upload['upload_id']}/file",
        headers=_headers(tokens["researcher"]),
    )
    assert replaced_download.content == b"Synthetic replacement file"
    second_upload = client.post(
        f"/api/v1/cases/{case_id}/uploads",
        headers=_headers(tokens["researcher"]),
        files={
            "file": (
                "second_synthetic_file.txt",
                b"Second synthetic record.",
                "text/plain",
            )
        },
        data={"synthetic_data_confirmed": "true"},
    )
    assert second_upload.status_code == 201
    assert len(
        client.get(
            f"/api/v1/cases/{case_id}/uploads",
            headers=_headers(tokens["researcher"]),
        ).json()
    ) == 2

    monkeypatch.setattr(
        case_management,
        "analyze_case",
        lambda parsed: {
            "case_id": "temporary",
            "status": "INSUFFICIENT_APPROVED_EVIDENCE",
            "file_count": len(parsed),
            "patient_data_persisted": False,
            "cnn_results": [],
        },
    )
    created_run = client.post(
        f"/api/v1/cases/{case_id}/analysis-runs",
        headers=_headers(tokens["researcher"]),
    )
    assert created_run.status_code == 201
    run = created_run.json()
    assert run["result"]["patient_data_persisted"] is True
    assert run["result"]["analysis_run_id"] == run["analysis_run_id"]
    assert run["result"]["source_uploads"][0]["upload_id"] == upload["upload_id"]
    assert len(run["result"]["source_uploads"]) == 2

    annotation = client.patch(
        f"/api/v1/cases/{case_id}/analysis-runs/{run['analysis_run_id']}",
        headers=_headers(tokens["researcher"]),
        json={"clinician_annotation": "Reviewed synthetic result"},
    )
    review_response = client.post(
        f"/api/v1/cases/{case_id}/reviews",
        headers=_headers(tokens["researcher"]),
        json={
            "analysis_run_id": run["analysis_run_id"],
            "reviewer_user_id": 2,
            "comments": "Please review this synthetic run.",
        },
    )
    assert annotation.status_code == 200
    assert annotation.json()["result"]["status"] == run["status"]
    assert review_response.status_code == 201
    review = review_response.json()
    pending_review = client.post(
        f"/api/v1/cases/{case_id}/reviews",
        headers=_headers(tokens["researcher"]),
        json={
            "analysis_run_id": run["analysis_run_id"],
            "reviewer_user_id": 2,
            "comments": "Pending synthetic review to remove.",
        },
    )
    assert pending_review.status_code == 201
    deleted_pending_review = client.delete(
        f"/api/v1/cases/reviews/{pending_review.json()['review_id']}",
        headers=_headers(tokens["researcher"]),
    )
    assert deleted_pending_review.status_code == 204

    reviewer_case = client.get(
        f"/api/v1/cases/{case_id}",
        headers=_headers(tokens["clinician"]),
    )
    decision = client.patch(
        f"/api/v1/cases/reviews/{review['review_id']}",
        headers=_headers(tokens["clinician"]),
        json={"status": "approved", "comments": "Reviewed; no clinical claim."},
    )
    assert reviewer_case.status_code == 200
    assert decision.status_code == 200
    assert decision.json()["status"] == "approved"
    assert decision.json()["request_comments"] == "Please review this synthetic run."
    assert decision.json()["review_comments"] == "Reviewed; no clinical claim."
    cannot_delete_reviewed_case = client.delete(
        f"/api/v1/cases/{case_id}",
        headers=_headers(tokens["researcher"]),
    )
    assert cannot_delete_reviewed_case.status_code == 409

    cannot_delete_reviewed_run = client.delete(
        f"/api/v1/cases/{case_id}/analysis-runs/{run['analysis_run_id']}",
        headers=_headers(tokens["researcher"]),
    )
    assert cannot_delete_reviewed_run.status_code == 409

    deleted_upload = client.delete(
        f"/api/v1/cases/{case_id}/uploads/{upload['upload_id']}",
        headers=_headers(tokens["researcher"]),
    )
    assert deleted_upload.status_code == 204
    missing_upload_file = client.get(
        f"/api/v1/cases/{case_id}/uploads/{upload['upload_id']}/file",
        headers=_headers(tokens["researcher"]),
    )
    assert missing_upload_file.status_code == 404


def test_admin_user_crud_and_last_admin_protection(crud_client):
    client, session_factory, tokens = crud_client
    admin_id = None
    with session_factory() as db:
        admin_id = db.query(User.id).filter(User.role == "admin").scalar()

    created = client.post(
        "/api/v1/admin/users",
        headers=_headers(tokens["admin"]),
        json={
            "email": "new-reviewer@example.com",
            "full_name": "New Reviewer",
            "password": "LongSyntheticPassword123!",
            "role": "reviewer",
        },
    )
    assert created.status_code == 201
    user_id = created.json()["id"]
    changed = client.patch(
        f"/api/v1/admin/users/{user_id}",
        headers=_headers(tokens["admin"]),
        json={"role": "clinician", "is_active": False},
    )
    listed = client.get("/api/v1/admin/users", headers=_headers(tokens["admin"]))
    deleted = client.delete(
        f"/api/v1/admin/users/{user_id}",
        headers=_headers(tokens["admin"]),
    )
    self_delete = client.delete(
        f"/api/v1/admin/users/{admin_id}",
        headers=_headers(tokens["admin"]),
    )
    last_admin_demotion = client.patch(
        f"/api/v1/admin/users/{admin_id}",
        headers=_headers(tokens["admin"]),
        json={"role": "researcher"},
    )

    assert changed.status_code == 200
    assert changed.json()["role"] == "clinician"
    assert any(item["id"] == user_id for item in listed.json())
    assert deleted.status_code == 204
    assert self_delete.status_code == 409
    assert last_admin_demotion.status_code == 409


def test_reference_crud_keeps_admin_write_access(
    crud_client,
    monkeypatch: pytest.MonkeyPatch,
):
    client, _, tokens = crud_client
    parsed_pdf = ParsedCaseFile(
        file_type="pdf",
        pages=[{"page": 1, "text": "Synthetic approved reference evidence."}],
    )
    monkeypatch.setattr(cases, "parse_case_file", lambda filename, content: parsed_pdf)
    monkeypatch.setattr(
        case_management,
        "parse_case_file",
        lambda filename, content: parsed_pdf,
    )
    monkeypatch.setattr(
        cases,
        "index_reference",
        lambda title, pages, reference_id: {
            "reference_id": reference_id,
            "chunks_indexed": 1,
        },
    )
    monkeypatch.setattr(
        case_management,
        "index_reference",
        lambda title, pages, reference_id: {
            "reference_id": reference_id,
            "chunks_indexed": 2,
        },
    )
    deleted_ids = []
    monkeypatch.setattr(
        case_management,
        "delete_reference",
        lambda reference_id: deleted_ids.append(reference_id),
    )

    denied = client.post(
        "/api/v1/cases/references",
        headers=_headers(tokens["researcher"]),
        data={"title": "Synthetic reference"},
        files={"file": ("reference.pdf", b"%PDF-synthetic", "application/pdf")},
    )
    created = client.post(
        "/api/v1/cases/references",
        headers=_headers(tokens["admin"]),
        data={"title": "Synthetic reference"},
        files={"file": ("reference.pdf", b"%PDF-synthetic", "application/pdf")},
    )
    unauthorized_list = client.get(
        "/api/v1/admin/users",
        headers=_headers(tokens["researcher"]),
    )
    assert denied.status_code == 403
    assert unauthorized_list.status_code == 403
    assert created.status_code == 200
    reference_id = created.json()["reference_id"]

    listed = client.get(
        "/api/v1/cases/references",
        headers=_headers(tokens["researcher"]),
    )
    replaced = client.put(
        f"/api/v1/cases/references/{reference_id}",
        headers=_headers(tokens["admin"]),
        data={"title": "Updated synthetic reference"},
        files={"file": ("updated.pdf", b"%PDF-updated", "application/pdf")},
    )
    removed = client.delete(
        f"/api/v1/cases/references/{reference_id}",
        headers=_headers(tokens["admin"]),
    )
    assert listed.status_code == 200
    assert len(listed.json()) == 1
    assert replaced.status_code == 200
    assert replaced.json()["chunks_indexed"] == 2
    assert removed.status_code == 204
    assert deleted_ids == [reference_id]
