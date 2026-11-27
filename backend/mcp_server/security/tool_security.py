from pathlib import Path

MAX_TEXT_LENGTH = 5000
MAX_IMAGE_SIZE = 10 * 1024 * 1024

def validate_text(text: str):
    if not isinstance(text, str):
        return False, "Input must be text."

    text = text.strip()

    if not text:
        return False, "Input cannot be empty."

    if len(text) > MAX_TEXT_LENGTH:
        return False, "Input exceeds maximum length."

    return True, "Accepted"

def validate_image_path(image_path: str):
    path = Path(image_path).resolve()

    if not path.exists():
        return False, "Image does not exist."

    if path.suffix.lower() not in {
        ".jpg", ".jpeg", ".png"
    }:
        return False, "Unsupported image format."

    if not path.is_file():
        return False, "Invalid file."

    if path.stat().st_size > MAX_IMAGE_SIZE:
        return False, "Image exceeds 10 MB."

    return True, "Accepted"