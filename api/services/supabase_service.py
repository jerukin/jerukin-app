from functools import lru_cache

from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

from api.config import get_settings

TABLE = "predictions"


@lru_cache
def get_pool() -> ConnectionPool:
    # prepare_threshold=None wajib kalau pakai pooler Supabase mode transaction (port 6543)
    return ConnectionPool(
        get_settings().database_url,
        min_size=1,
        max_size=5,
        kwargs={"row_factory": dict_row, "prepare_threshold": None},
        open=True,
    )


def save_prediction(row: dict) -> dict:
    with get_pool().connection() as conn:
        return conn.execute(
            f"""
            INSERT INTO {TABLE}
              (session_id, image_url, cloudinary_public_id,
               predicted_label, confidence, probabilities)
            VALUES (%s, %s, %s, %s, %s, %s)
            RETURNING *
            """,
            (
                row["session_id"],
                row["image_url"],
                row["cloudinary_public_id"],
                row["predicted_label"],
                row["confidence"],
                Jsonb(row["probabilities"]),
            ),
        ).fetchone()


def list_history(session_id: str, limit: int = 20) -> list[dict]:
    with get_pool().connection() as conn:
        return conn.execute(
            f"""
            SELECT id, image_url, predicted_label,probabilities, confidence, feedback_label, created_at
            FROM {TABLE}
            WHERE session_id = %s
            ORDER BY created_at DESC
            LIMIT %s
            """,
            (session_id, limit),
        ).fetchall()
