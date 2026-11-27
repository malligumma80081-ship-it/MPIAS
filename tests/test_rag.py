from backend.rag.chunking import create_chunks


def test_chunk_creation():
    pages = [
        {
            "page": 1,
            "text": "A " * 1200
        }
    ]

    chunks = create_chunks(
        pages,
        chunk_size=500,
        overlap=100
    )

    assert len(chunks) > 1
    assert chunks[0]["page"] == 1
    assert chunks[0]["chunk_id"] == 0
    assert all(chunk["text"] for chunk in chunks)


def test_chunk_overlap_validation():
    pages = [{"page": 1, "text": "Sample text"}]

    try:
        create_chunks(pages, chunk_size=100, overlap=100)
        assert False, "Expected ValueError"
    except ValueError:
        assert True


def test_empty_pages():
    assert create_chunks([]) == []