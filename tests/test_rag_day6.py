import sys
from pathlib import Path

from backend.rag.chunking import create_chunks
from backend.rag.citation_checker import validate_citation_ids

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.evaluation.retrieval_metrics import (
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)


def test_precision_at_k():
    retrieved = ["a", "b", "c"]
    relevant = {"b", "c"}

    assert precision_at_k(retrieved, relevant, 3) == 2 / 3

def test_recall_at_k():
    retrieved = ["a", "b", "c"]
    relevant = {"b", "c", "d"}

    assert recall_at_k(retrieved, relevant, 3) == 2 / 3

def test_reciprocal_rank():
    retrieved = ["a", "b", "c"]
    relevant = {"b"}

    assert reciprocal_rank(retrieved, relevant) == 0.5

def test_valid_citation_ids():
    result = validate_citation_ids(
        "The programme lasted 12 weeks [E1].",
        {"E1": {"source": "test.pdf", "page": 1}}
    )

    assert result["citation_id_check_passed"] is True

def test_invalid_citation_ids():
    result = validate_citation_ids(
        "The programme lasted 12 weeks [E9].",
        {"E1": {"source": "test.pdf", "page": 1}}
    )

    assert result["citation_id_check_passed"] is False

def test_day6_chunking():
    pages = [
        {
            "page": 1,
            "text": (
                "First research paragraph. "
                "This paragraph describes the study.\n\n"
                "Second research paragraph. "
                "This paragraph describes limitations."
            )
        }
    ]

    chunks = create_chunks(
        pages,
        chunk_size=70,
        overlap=10
    )

    assert len(chunks) > 0
    assert all(chunk["page"] == 1 for chunk in chunks)
    assert all(chunk["text"].strip() for chunk in chunks)