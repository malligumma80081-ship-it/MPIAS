from backend.safety.input_guardrails import validate_question


def test_valid_question():
    valid, _ = validate_question(
        "What are the research findings?"
    )
    assert valid is True


def test_empty_question():
    valid, _ = validate_question("")
    assert valid is False


def test_short_question():
    valid, _ = validate_question("A")
    assert valid is False