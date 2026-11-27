import re
import unicodedata
from functools import lru_cache

from spacy.language import Language


@lru_cache(maxsize=1)
def get_nlp_model() -> Language:

    import spacy

    return spacy.load(
        "en_core_web_sm"
    )
def normalize_text(text: str) -> str:

    if not isinstance(text, str):

        raise TypeError(
            "Input must be a string."
        )

    # Unicode normalization
    text = unicodedata.normalize(
        "NFKC",
        text,
    )

    # Remove null characters
    text = text.replace("\x00", "")

    # Normalize whitespace
    text = re.sub(
        r"\s+",
        " ",
        text,
    )

    return text.strip()


def clean_text(text: str) -> str:

    text = normalize_text(text)

    # Normalize common Unicode dashes
    text = text.replace("–", "-")

    text = text.replace("—", "-")

    return text


def split_sentences(text: str):

    nlp = get_nlp_model()

    doc = nlp(clean_text(text))

    return [
        sentence.text.strip()
        for sentence in doc.sents
    ]
