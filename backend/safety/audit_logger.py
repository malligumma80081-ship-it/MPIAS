import datetime
import hashlib
import json
from pathlib import Path

AUDIT_FILE = Path("reports/safety/audit_log.jsonl")


def log_event(
    event_type: str,
    question: str,
    status: str
):
    AUDIT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    question_hash = hashlib.sha256(
        question.encode("utf-8")
    ).hexdigest()

    record = {
        "timestamp": datetime.datetime.now(
            datetime.UTC
        ).isoformat(),
        "event_type": event_type,
        "question_hash": question_hash,
        "status": status
    }

    with AUDIT_FILE.open(
        "a",
        encoding="utf-8"
    ) as file:
        file.write(
            json.dumps(record) + "\n"
        )