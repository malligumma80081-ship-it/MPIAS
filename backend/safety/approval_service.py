import datetime
import sqlite3
from pathlib import Path
from uuid import uuid4

DB_PATH = Path("safety_reviews.db")


def get_connection():
    return sqlite3.connect(DB_PATH)


def initialize_approval_db():
    with get_connection() as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS reviews (
                review_id TEXT PRIMARY KEY,
                answer TEXT NOT NULL,
                status TEXT NOT NULL,
                reviewer TEXT,
                comments TEXT,
                created_at TEXT NOT NULL,
                reviewed_at TEXT
            )
        """)


def create_review(answer: str):
    initialize_approval_db()
    review_id = str(uuid4())

    with get_connection() as connection:
        connection.execute(
            """
            INSERT INTO reviews (
                review_id, answer, status, created_at
            )
            VALUES (?, ?, ?, ?)
            """,
            (
                review_id,
                answer,
                "PENDING_REVIEW",
                datetime.datetime.now(datetime.UTC).isoformat()
            )
        )

    return review_id


def get_review(review_id: str):
    with get_connection() as connection:
        connection.row_factory = sqlite3.Row

        row = connection.execute(
            "SELECT * FROM reviews WHERE review_id = ?",
            (review_id,)
        ).fetchone()

    return dict(row) if row else None


def list_reviews(limit: int = 50):
    initialize_approval_db()
    with get_connection() as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute(
            """
            SELECT review_id, status, reviewer, comments,
                   created_at, reviewed_at, answer
            FROM reviews
            ORDER BY created_at DESC
            LIMIT ?
            """,
            (limit,)
        ).fetchall()
    return [dict(row) for row in rows]


def update_review(
    review_id: str,
    status: str,
    reviewer: str,
    comments: str = ""
):
    if status not in {"APPROVED", "REJECTED"}:
        raise ValueError("Invalid review status.")

    with get_connection() as connection:
        cursor = connection.execute(
            """
            UPDATE reviews
            SET status = ?,
                reviewer = ?,
                comments = ?,
                reviewed_at = ?
            WHERE review_id = ?
              AND status = 'PENDING_REVIEW'
            """,
            (
                status,
                reviewer,
                comments,
                datetime.datetime.now(datetime.UTC).isoformat(),
                review_id
            )
        )

    return cursor.rowcount == 1