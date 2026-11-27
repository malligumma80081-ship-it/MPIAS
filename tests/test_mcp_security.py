import sys
from pathlib import Path

from backend.mcp_server.security.tool_security import validate_image_path, validate_text

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

def test_valid_text():
    valid, _ = validate_text("Research question")
    assert valid is True

def test_empty_text():
    valid, _ = validate_text("")
    assert valid is False

def test_oversized_text():
    valid, _ = validate_text("A" * 6000)
    assert valid is False

def test_missing_image():
    valid, _ = validate_image_path(
        "uploads/missing.png"
    )
    assert valid is False