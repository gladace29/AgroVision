"""SQLite authentication and per-user prediction history storage for AgroVision AI."""
import json
import os
import secrets
import sqlite3
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple
from werkzeug.security import check_password_hash, generate_password_hash

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "agrovision_users.db")


def _get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db() -> None:
    with _get_conn() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                email TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                token TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS prediction_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                module TEXT NOT NULL,
                title TEXT NOT NULL,
                summary TEXT NOT NULL,
                confidence REAL,
                input_json TEXT,
                result_json TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_history_user_time ON prediction_history (user_id, id DESC)"
        )
        conn.commit()


def create_user(name: str, email: str, password: str) -> Tuple[Dict[str, Any], str]:
    clean_name = (name or "").strip()
    clean_email = (email or "").strip().lower()
    if len(clean_name) < 2:
        raise ValueError("Name must be at least 2 characters.")
    if "@" not in clean_email or "." not in clean_email.split("@")[-1]:
        raise ValueError("Please enter a valid email address.")
    if not password or len(password) < 6:
        raise ValueError("Password must be at least 6 characters.")

    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    pw_hash = generate_password_hash(password)
    token = secrets.token_urlsafe(32)

    with _get_conn() as conn:
        existing = conn.execute("SELECT id FROM users WHERE email = ?", (clean_email,)).fetchone()
        if existing:
            raise ValueError("An account with this email already exists.")
        cur = conn.execute(
            "INSERT INTO users (name, email, password_hash, created_at) VALUES (?, ?, ?, ?)",
            (clean_name, clean_email, pw_hash, now),
        )
        user_id = cur.lastrowid
        conn.execute(
            "INSERT INTO sessions (token, user_id, created_at) VALUES (?, ?, ?)",
            (token, user_id, now),
        )
        conn.commit()

    return {"id": user_id, "name": clean_name, "email": clean_email, "created_at": now}, token


def authenticate_user(email: str, password: str) -> Optional[Tuple[Dict[str, Any], str]]:
    clean_email = (email or "").strip().lower()
    if not clean_email or not password:
        return None

    with _get_conn() as conn:
        row = conn.execute(
            "SELECT id, name, email, password_hash, created_at FROM users WHERE email = ?",
            (clean_email,),
        ).fetchone()
        if not row or not check_password_hash(row["password_hash"], password):
            return None

        token = secrets.token_urlsafe(32)
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        conn.execute(
            "INSERT INTO sessions (token, user_id, created_at) VALUES (?, ?, ?)",
            (token, row["id"], now),
        )
        conn.commit()

    return {
        "id": row["id"],
        "name": row["name"],
        "email": row["email"],
        "created_at": row["created_at"],
    }, token


def get_user_by_token(token: Optional[str]) -> Optional[Dict[str, Any]]:
    if not token:
        return None
    with _get_conn() as conn:
        row = conn.execute(
            """
            SELECT u.id, u.name, u.email, u.created_at
            FROM sessions s
            JOIN users u ON u.id = s.user_id
            WHERE s.token = ?
            """,
            (token,),
        ).fetchone()
        if not row:
            return None
        return dict(row)


def logout_token(token: Optional[str]) -> None:
    if not token:
        return
    with _get_conn() as conn:
        conn.execute("DELETE FROM sessions WHERE token = ?", (token,))
        conn.commit()


def save_history(
    user_id: int,
    module: str,
    title: str,
    summary: str,
    confidence: Optional[float] = None,
    input_data: Optional[Dict[str, Any]] = None,
    result_data: Optional[Dict[str, Any]] = None,
) -> int:
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with _get_conn() as conn:
        cur = conn.execute(
            """
            INSERT INTO prediction_history
            (user_id, module, title, summary, confidence, input_json, result_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user_id,
                module,
                title,
                summary,
                confidence,
                json.dumps(input_data or {}),
                json.dumps(result_data or {}),
                now,
            ),
        )
        conn.commit()
        return cur.lastrowid


def get_history(user_id: int, module: Optional[str] = None, limit: int = 50) -> List[Dict[str, Any]]:
    with _get_conn() as conn:
        if module and module in ("pest", "fertilizer", "crop"):
            rows = conn.execute(
                """
                SELECT id, module, title, summary, confidence, input_json, result_json, created_at
                FROM prediction_history
                WHERE user_id = ? AND module = ?
                ORDER BY id DESC LIMIT ?
                """,
                (user_id, module, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT id, module, title, summary, confidence, input_json, result_json, created_at
                FROM prediction_history
                WHERE user_id = ?
                ORDER BY id DESC LIMIT ?
                """,
                (user_id, limit),
            ).fetchall()

    items: List[Dict[str, Any]] = []
    for r in rows:
        items.append(
            {
                "id": r["id"],
                "module": r["module"],
                "title": r["title"],
                "summary": r["summary"],
                "confidence": r["confidence"],
                "input_data": json.loads(r["input_json"] or "{}"),
                "result_data": json.loads(r["result_json"] or "{}"),
                "created_at": r["created_at"],
            }
        )
    return items


def delete_history_item(user_id: int, item_id: int) -> bool:
    with _get_conn() as conn:
        cur = conn.execute(
            "DELETE FROM prediction_history WHERE id = ? AND user_id = ?",
            (item_id, user_id),
        )
        conn.commit()
        return cur.rowcount > 0


def clear_history(user_id: int) -> int:
    with _get_conn() as conn:
        cur = conn.execute("DELETE FROM prediction_history WHERE user_id = ?", (user_id,))
        conn.commit()
        return cur.rowcount


init_db()
