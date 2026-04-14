"""
CARA Phase 3 - Real-Time Stream Simulator
Simulates live student data arriving from LMS in real-time.
Uses FastAPI + threading — no Kafka installation needed.

In production: replace with actual LMS webhook or Kafka consumer.
"""

import os
import time
import json
import threading
import pandas as pd
import numpy as np
from datetime import datetime
from collections import deque

PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "processed")

# ── Shared in-memory stream buffer ───────────────────────────────────────────
# Stores last 100 processed events for dashboard consumption
stream_buffer = deque(maxlen=100)
stream_lock   = threading.Lock()
stream_active = threading.Event()


def load_students():
    """Load master student dataset as stream source."""
    path = os.path.join(PROCESSED_DIR, "master_students.csv")
    if not os.path.exists(path):
        print("⚠️  master_students.csv not found. Run run_all.py first.")
        return None
    df = pd.read_csv(path)
    print(f"✅ Stream source loaded: {len(df)} students")
    return df


def simulate_realtime_event(row: pd.Series) -> dict:
    """
    Simulate a real-time LMS event for a student.
    In production: this comes from actual LMS webhook.
    """
    # Add realistic noise to simulate live data variation
    noise = lambda x, pct=0.05: x * (1 + np.random.uniform(-pct, pct))

    return {
        "timestamp"           : datetime.now().isoformat(),
        "id_student"          : int(row["id_student"]),
        "event_type"          : np.random.choice(
            ["login", "submit", "resource_view", "assessment", "logout"],
            p=[0.35, 0.15, 0.30, 0.10, 0.10]),
        # Core features
        "num_of_prev_attempts": int(row.get("num_of_prev_attempts", 0)),
        "studied_credits"     : int(row.get("studied_credits", 60)),
        "education_level"     : int(row.get("education_level", 2)),
        "age_numeric"         : int(row.get("age_numeric", 0)),
        "gender_binary"       : int(row.get("gender_binary", 0)),
        "disability_binary"   : int(row.get("disability_binary", 0)),
        "imd_numeric"         : int(row.get("imd_numeric", 5)),
        "total_clicks"        : int(noise(row.get("total_clicks", 100))),
        "active_days"         : int(row.get("active_days", 30)),
        "avg_clicks_per_day"  : float(noise(row.get("avg_clicks_per_day", 5))),
        "max_clicks_day"      : int(noise(row.get("max_clicks_day", 20))),
        "last_active_day"     : int(row.get("last_active_day", 200)),
        "first_active_day"    : int(row.get("first_active_day", 5)),
        "unique_resources"    : int(noise(row.get("unique_resources", 20))),
        "late_early_ratio"    : float(noise(row.get("late_early_ratio", 1.0))),
        "avg_score"           : float(noise(row.get("avg_score", 60))),
        "min_score"           : float(row.get("min_score", 40)),
        "max_score"           : float(row.get("max_score", 80)),
        "std_score"           : float(noise(row.get("std_score", 10))),
        "num_assessments"     : int(row.get("num_assessments", 5)),
        "avg_days_early"      : float(row.get("avg_days_early", 2)),
        "late_submissions"    : int(row.get("late_submissions", 0)),
        "score_trend"         : float(noise(row.get("score_trend", 0))),
        "date_registration"   : int(row.get("date_registration", -30)),
        "registered_early"    : int(row.get("registered_early", 1)),
        "final_result"        : str(row.get("final_result", "Unknown")),
        "code_module"         : str(row.get("code_module", "AAA")),
    }


def stream_worker(interval_seconds: float = 1.0):
    """
    Background thread: continuously streams student events.
    Cycles through all students, simulating live LMS activity.
    """
    df = load_students()
    if df is None:
        return

    print(f"🚀 Stream started — emitting 1 event every {interval_seconds}s")
    idx = 0

    while stream_active.is_set():
        row   = df.iloc[idx % len(df)]
        event = simulate_realtime_event(row)

        with stream_lock:
            stream_buffer.append(event)

        idx += 1
        time.sleep(interval_seconds)

    print("⏹️  Stream stopped.")


def start_stream(interval_seconds: float = 1.0):
    """Start the background stream thread."""
    stream_active.set()
    t = threading.Thread(target=stream_worker,
                         args=(interval_seconds,), daemon=True)
    t.start()
    print(f"✅ Real-time stream started (interval: {interval_seconds}s)")
    return t


def stop_stream():
    """Stop the background stream thread."""
    stream_active.clear()
    print("⏹️  Stream stop signal sent.")


def get_latest_events(n: int = 10) -> list:
    """Get the latest n events from the stream buffer."""
    with stream_lock:
        events = list(stream_buffer)[-n:]
    return events


def get_stream_stats() -> dict:
    """Get current stream statistics."""
    with stream_lock:
        n = len(stream_buffer)
    return {
        "buffer_size"   : n,
        "stream_active" : stream_active.is_set(),
        "timestamp"     : datetime.now().isoformat(),
    }


if __name__ == "__main__":
    # Test the stream
    t = start_stream(interval_seconds=0.5)
    print("Streaming for 5 seconds...")
    time.sleep(5)
    events = get_latest_events(5)
    print(f"\nLast 5 events:")
    for e in events:
        print(f"  [{e['timestamp']}] Student {e['id_student']} — {e['event_type']}")
    stop_stream()
    time.sleep(1)
    print("Done.")