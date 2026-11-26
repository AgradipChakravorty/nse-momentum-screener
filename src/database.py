import os
import sqlite3
from contextlib import contextmanager
from typing import Optional

DEFAULT_DB_PATH = "momentum_model.db"


def get_db_path() -> str:
    """Resolve SQLite file path from DB_PATH env var, ensuring parent dir exists."""
    db_path = os.environ.get("DB_PATH", DEFAULT_DB_PATH).strip() or DEFAULT_DB_PATH
    parent = os.path.dirname(db_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    return db_path


@contextmanager
def get_connection():
    conn = sqlite3.connect(get_db_path(), timeout=30.0)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    """Create required tables if they do not exist."""
    with get_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS stock_metrics (
                symbol TEXT PRIMARY KEY,
                company_name TEXT,
                series TEXT,
                market_cap_inr REAL,
                market_cap_cr REAL,
                last_price REAL,
                peak_price REAL,
                trading_days INTEGER,
                ret_1m REAL,
                ret_3m REAL,
                vol_1m REAL,
                vol_3m REAL,
                risk_adj_1m REAL,
                risk_adj_3m REAL,
                z_1m REAL,
                z_3m REAL,
                z_avg REAL,
                pos_1m REAL,
                pos_3m REAL,
                pos_avg REAL,
                raw_rank INTEGER,
                final_rank INTEGER,
                in_top_30 INTEGER DEFAULT 0,
                dropped_50pct INTEGER DEFAULT 0,
                status_note TEXT DEFAULT '',
                updated_at TEXT
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS sync_metadata (
                key TEXT PRIMARY KEY,
                value TEXT
            )
            """
        )


def get_meta(key: str) -> Optional[str]:
    init_db()
    with get_connection() as conn:
        row = conn.execute("SELECT value FROM sync_metadata WHERE key = ?", (key,)).fetchone()
        return row["value"] if row else None


def set_meta(key: str, value: str) -> None:
    init_db()
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO sync_metadata (key, value) VALUES (?, ?)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value
            """,
            (key, value),
        )
