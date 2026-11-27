import re


def validate_citations(
    answer: str,
    evidence_map: dict
):
    cited = set(
        re.findall(r"\[(E\d+)\]", answer)
    )

    available = set(evidence_map.keys())

    invalid = cited - available

    return {
        "cited_evidence": sorted(cited),
        "invalid_evidence": sorted(invalid),
        "all_ids_exist": len(invalid) == 0,
        "has_citations": bool(cited),
        "human_review_required": True
    }