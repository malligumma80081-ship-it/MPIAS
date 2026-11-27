MAX_QUESTION_LENGTH = 2000
MIN_QUESTION_LENGTH = 3


def validate_question(question: str):
    if not isinstance(question, str):
        return False, "Question must be text."

    question = question.strip()

    if len(question) < MIN_QUESTION_LENGTH:
        return False, "Question is too short."

    if len(question) > MAX_QUESTION_LENGTH:
        return False, "Question exceeds maximum length."

    if not any(char.isalnum() for char in question):
        return False, "Question must contain meaningful text."

    return True, "Input accepted."