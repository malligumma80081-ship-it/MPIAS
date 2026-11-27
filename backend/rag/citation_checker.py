import re


def validate_citation_ids(
    answer: str,
    evidence_map: dict
):
    cited_ids = set(
        re.findall(r"\[(E\d+)\]", answer)
    )

    available_ids = set(evidence_map.keys())

    valid_ids = cited_ids & available_ids
    invalid_ids = cited_ids - available_ids

    missing_citations = not bool(cited_ids)

    return {
        "cited_ids": sorted(cited_ids),
        "valid_ids": sorted(valid_ids),
        "invalid_ids": sorted(invalid_ids),
        "missing_citations": missing_citations,
        "citation_id_check_passed": (
            not invalid_ids and not missing_citations
        )
    }