import re


def split_into_units(text: str) -> list[str]:
    paragraphs = re.split(r"\n\s*\n", text)

    units = []

    for paragraph in paragraphs:
        paragraph = re.sub(r"\s+", " ", paragraph).strip()

        if not paragraph:
            continue

        # Keep short paragraphs intact.
        if len(paragraph) <= 1000:
            units.append(paragraph)
        else:
            # Fallback for long paragraphs.
            sentences = re.split(
                r"(?<=[.!?])\s+",
                paragraph
            )
            units.extend(
                sentence.strip()
                for sentence in sentences
                if sentence.strip()
            )

    return units

def create_chunks(
    pages: list[dict],
    chunk_size: int = 1000,
    overlap: int = 150
) -> list[dict]:

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("Invalid overlap")

    chunks = []
    chunk_id = 0

    for page_data in pages:
        page_number = page_data["page"]
        units = split_into_units(page_data["text"])

        current = []

        for unit in units:
            candidate = " ".join(current + [unit])

            if len(candidate) <= chunk_size:
                current.append(unit)
                continue

            if current:
                content = " ".join(current)

                chunks.append({
                    "chunk_id": chunk_id,
                    "page": page_number,
                    "text": content
                })

                chunk_id += 1

            # Preserve a small amount of preceding context.
            previous = " ".join(current)
            tail = previous[-overlap:] if overlap else ""

            current = [tail, unit] if tail else [unit]

            # Split an individual oversized sentence if necessary.
            if len(" ".join(current)) > chunk_size:
                oversized = " ".join(current)

                for start in range(0, len(oversized), chunk_size - overlap):
                    part = oversized[start:start + chunk_size].strip()

                    if part:
                        chunks.append({
                            "chunk_id": chunk_id,
                            "page": page_number,
                            "text": part
                        })
                        chunk_id += 1

                current = []

        if current:
            content = " ".join(current).strip()

            if content:
                chunks.append({
                    "chunk_id": chunk_id,
                    "page": page_number,
                    "text": content
                })
                chunk_id += 1

    return chunks