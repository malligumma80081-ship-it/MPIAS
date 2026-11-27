import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.safety.phi_detector import detect_phi, redact_phi


def test_email_detection():
    result = detect_phi("Email: test@example.com")

    assert any(
        item["type"] == "EMAIL"
        for item in result
    )


def test_phone_detection():
    result = detect_phi("Phone: 9876543210")

    assert any(
        item["type"] == "PHONE"
        for item in result
    )


def test_redaction():
    result = redact_phi(
        "Contact test@example.com"
    )

    assert "test@example.com" not in result