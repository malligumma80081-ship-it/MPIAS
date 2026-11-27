
import spacy

from backend.nlp.preprocessing.text_cleaner import (
    clean_text,
)

nlp = spacy.load(
    "en_core_web_sm"
)


def tokenize_text(text: str):

    doc = nlp(
        clean_text(text)
    )

    tokens = []

    for token in doc:

        tokens.append({

            "text": token.text,

            "lemma": token.lemma_,

            "pos": token.pos_,

            "is_alpha": token.is_alpha,

            "is_stop": token.is_stop,

        })

    return tokens


def extract_sentences(text: str):

    doc = nlp(
        clean_text(text)
    )

    return [
        sentence.text
        for sentence in doc.sents
    ]
