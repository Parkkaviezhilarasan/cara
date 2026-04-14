"""
CARA - Database Layer
SQLite storage for predictions, alerts, and student history.
No PostgreSQL installation needed — SQLite works out of the box.
Upgrade path: swap sqlite3 for psycopg2 for PostgreSQL in production.
"""

import os
import sqlite3
import json
import pandas as pd
from datetime import datetime

DB_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "cara.db")


def get_connection():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Create all tables if they don't exist."""
    conn = get_connection()
    cur  = conn.cursor()

    # Predictions table
    cur.execute("""
    CREATE TABLE IF NOT EXISTS predictions (
        id            INTEGER PRIMARY KEY AUTOINCREMENT,
        student_id    INTEGER NOT NULL,
        timestamp     TEXT    NOT NULL,
        dropout_risk  REAL,
        drift_risk    REAL,
        placement     REAL,
        burnout_risk  REAL,
        confusion     REAL,
        isolation     REAL,
        cara_index    REAL,
        priority      TEXT,
        final_result  TEXT,
        code_module   TEXT
    )""")

    # Alerts table
    cur.execute("""
    CREATE TABLE IF NOT EXISTS alerts (
        id          INTEGER PRIMARY KEY AUTOINCREMENT,
        student_id  INTEGER NOT NULL,
        timestamp   TEXT    NOT NULL,
        level       TEXT    NOT NULL,
        module      TEXT,
        message     TEXT,
        resolved    INTEGER DEFAULT 0,
        resolved_at TEXT
    )""")

    # Student history table
    cur.execute("""
    CREATE TABLE IF NOT EXISTS student_history (
        id           INTEGER PRIMARY KEY AUTOINCREMENT,
        student_id   INTEGER NOT NULL,
        date         TEXT    NOT NULL,
        avg_score    REAL,
        total_clicks INTEGER,
        active_days  INTEGER,
        cara_index   REAL
    )""")

    # Interventions table
    cur.execute("""
    CREATE TABLE IF NOT EXISTS interventions (
        id          INTEGER PRIMARY KEY AUTOINCREMENT,
        student_id  INTEGER NOT NULL,
        timestamp   TEXT    NOT NULL,
        type        TEXT,
        notes       TEXT,
        created_by  TEXT
    )""")

    conn.commit()
    conn.close()
    print(f"✅ Database initialized: {DB_PATH}")


def save_prediction(pred: dict):
    """Save a single student prediction to DB."""
    conn = get_connection()
    conn.execute("""
    INSERT INTO predictions
    (student_id, timestamp, dropout_risk, drift_risk, placement,
     burnout_risk, confusion, isolation, cara_index, priority,
     final_result, code_module)
    VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
    """, (
        pred.get("student_id"),
        pred.get("timestamp", datetime.now().isoformat()),
        pred.get("dropout", 0),
        pred.get("drift", 0),
        pred.get("placement", 0),
        pred.get("burnout", 0),
        pred.get("confusion", 0),
        pred.get("isolation", 0),
        pred.get("cara_index", 0),
        pred.get("priority", "LOW"),
        pred.get("final_result", "Unknown"),
        pred.get("code_module", "Unknown"),
    ))
    conn.commit()
    conn.close()


def save_predictions_batch(preds: list):
    """Save multiple predictions at once."""
    conn = get_connection()
    conn.executemany("""
    INSERT INTO predictions
    (student_id, timestamp, dropout_risk, drift_risk, placement,
     burnout_risk, confusion, isolation, cara_index, priority,
     final_result, code_module)
    VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
    """, [(
        p.get("student_id"), p.get("timestamp", datetime.now().isoformat()),
        p.get("dropout",0), p.get("drift",0), p.get("placement",0),
        p.get("burnout",0), p.get("confusion",0), p.get("isolation",0),
        p.get("cara_index",0), p.get("priority","LOW"),
        p.get("final_result","Unknown"), p.get("code_module","Unknown"),
    ) for p in preds])
    conn.commit()
    conn.close()


def save_alert(alert: dict):
    conn = get_connection()
    conn.execute("""
    INSERT INTO alerts (student_id, timestamp, level, module, message)
    VALUES (?,?,?,?,?)
    """, (
        alert.get("student_id"),
        alert.get("timestamp", datetime.now().isoformat()),
        alert.get("level", "MEDIUM"),
        alert.get("module", "unknown"),
        alert.get("message", ""),
    ))
    conn.commit()
    conn.close()


def get_latest_predictions(limit: int = 200) -> pd.DataFrame:
    conn = get_connection()
    df = pd.read_sql(f"""
    SELECT * FROM predictions
    ORDER BY timestamp DESC LIMIT {limit}
    """, conn)
    conn.close()
    return df


def get_student_history(student_id: int) -> pd.DataFrame:
    conn = get_connection()
    df = pd.read_sql("""
    SELECT * FROM predictions
    WHERE student_id = ?
    ORDER BY timestamp ASC
    """, conn, params=(student_id,))
    conn.close()
    return df


def get_unresolved_alerts(limit: int = 50) -> pd.DataFrame:
    conn = get_connection()
    df = pd.read_sql(f"""
    SELECT * FROM alerts
    WHERE resolved = 0
    ORDER BY timestamp DESC LIMIT {limit}
    """, conn)
    conn.close()
    return df


def resolve_alert(alert_id: int):
    conn = get_connection()
    conn.execute("""
    UPDATE alerts SET resolved=1, resolved_at=?
    WHERE id=?
    """, (datetime.now().isoformat(), alert_id))
    conn.commit()
    conn.close()


def add_intervention(student_id: int, itype: str,
                     notes: str, created_by: str = "system"):
    conn = get_connection()
    conn.execute("""
    INSERT INTO interventions (student_id, timestamp, type, notes, created_by)
    VALUES (?,?,?,?,?)
    """, (student_id, datetime.now().isoformat(), itype, notes, created_by))
    conn.commit()
    conn.close()


def get_db_stats() -> dict:
    conn = get_connection()
    cur  = conn.cursor()
    stats = {}
    for table in ["predictions", "alerts", "interventions"]:
        cur.execute(f"SELECT COUNT(*) FROM {table}")
        stats[table] = cur.fetchone()[0]
    conn.close()
    return stats


if __name__ == "__main__":
    init_db()
    stats = get_db_stats()
    print("DB Stats:", stats)