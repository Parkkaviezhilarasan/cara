"""
CARA - Alert System
Generates and sends alerts for high-risk students.
Supports: in-app alerts, email (SMTP), log file.
"""

import os
import json
import smtplib
import logging
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from datetime import datetime
from collections import deque

# ── Config ────────────────────────────────────────────────────────────────────
ALERT_LOG   = os.path.join(os.path.dirname(__file__), "..", "data", "alerts.log")
CONFIG_FILE = os.path.join(os.path.dirname(__file__), "alert_config.json")

# In-memory alert store (last 100 alerts)
_alert_store = deque(maxlen=100)

logging.basicConfig(
    filename=ALERT_LOG,
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)


def load_config() -> dict:
    """Load alert configuration."""
    default_config = {
        "email_enabled"     : False,
        "smtp_host"         : "smtp.gmail.com",
        "smtp_port"         : 587,
        "sender_email"      : "cara.system@college.edu",
        "sender_password"   : "your_app_password",
        "recipient_emails"  : ["counselor@college.edu"],
        "thresholds": {
            "cara_critical" : 70,
            "dropout_high"  : 0.75,
            "burnout_high"  : 0.70,
            "isolation_high": 0.65,
        }
    }
    if not os.path.exists(CONFIG_FILE):
        os.makedirs(os.path.dirname(CONFIG_FILE), exist_ok=True)
        with open(CONFIG_FILE, "w") as f:
            json.dump(default_config, f, indent=2)
        return default_config
    with open(CONFIG_FILE) as f:
        return json.load(f)


def generate_alerts(scores: dict) -> list:
    """
    Generate alerts from prediction scores.
    Returns list of alert dicts.
    """
    config    = load_config()
    thresholds= config["thresholds"]
    alerts    = []
    sid       = scores.get("student_id", "unknown")
    ts        = datetime.now().isoformat()

    if scores.get("cara_index", 0) >= thresholds["cara_critical"]:
        alerts.append({
            "student_id": sid, "timestamp": ts,
            "level"  : "CRITICAL",
            "module" : "fusion",
            "message": f"Student {sid} CARA Index {scores['cara_index']:.0f}/100 — Immediate intervention required",
        })

    if scores.get("dropout", 0) >= thresholds["dropout_high"]:
        alerts.append({
            "student_id": sid, "timestamp": ts,
            "level"  : "HIGH",
            "module" : "dropout",
            "message": f"Student {sid} dropout probability: {scores['dropout']:.0%}",
        })

    if scores.get("burnout", 0) >= thresholds["burnout_high"]:
        alerts.append({
            "student_id": sid, "timestamp": ts,
            "level"  : "HIGH",
            "module" : "burnout",
            "message": f"Student {sid} burnout detected: {scores['burnout']:.0%}",
        })

    if scores.get("isolation", 0) >= thresholds["isolation_high"]:
        alerts.append({
            "student_id": sid, "timestamp": ts,
            "level"  : "MEDIUM",
            "module" : "isolation",
            "message": f"Student {sid} social isolation signal: {scores['isolation']:.0%}",
        })

    return alerts


def dispatch_alert(alert: dict, save_to_db: bool = True):
    """
    Dispatch a single alert:
    1. Store in memory
    2. Log to file
    3. Send email (if enabled)
    4. Save to DB (if enabled)
    """
    # 1. Memory store
    _alert_store.append(alert)

    # 2. Log
    logging.info(f"[{alert['level']}] Student {alert['student_id']} — {alert['message']}")

    # 3. Email
    config = load_config()
    if config.get("email_enabled", False):
        try:
            send_email_alert(alert, config)
        except Exception as e:
            logging.error(f"Email failed: {e}")

    # 4. DB
    if save_to_db:
        try:
            from database.db import save_alert
            save_alert(alert)
        except Exception:
            pass


def dispatch_all(alerts: list):
    """Dispatch a list of alerts."""
    for alert in alerts:
        dispatch_alert(alert)


def send_email_alert(alert: dict, config: dict):
    """Send email notification for critical alert."""
    msg = MIMEMultipart("alternative")
    msg["Subject"] = f"[CARA {alert['level']}] Student {alert['student_id']} needs attention"
    msg["From"]    = config["sender_email"]
    msg["To"]      = ", ".join(config["recipient_emails"])

    html = f"""
    <html><body>
    <h2 style='color:{"red" if alert["level"]=="CRITICAL" else "orange"}'>
        🎓 CARA Alert — {alert["level"]}
    </h2>
    <p><strong>Student ID:</strong> {alert["student_id"]}</p>
    <p><strong>Module:</strong> {alert["module"]}</p>
    <p><strong>Message:</strong> {alert["message"]}</p>
    <p><strong>Time:</strong> {alert["timestamp"]}</p>
    <hr>
    <p style='color:gray'>CARA — Cognitive & Academic Real-time Advisor</p>
    </body></html>
    """
    msg.attach(MIMEText(html, "html"))

    with smtplib.SMTP(config["smtp_host"], config["smtp_port"]) as server:
        server.starttls()
        server.login(config["sender_email"], config["sender_password"])
        server.send_message(msg)


def get_recent_alerts(n: int = 20) -> list:
    """Get recent in-memory alerts."""
    return list(_alert_store)[-n:]


def get_critical_count() -> int:
    return sum(1 for a in _alert_store if a.get("level") == "CRITICAL")


def process_and_alert(scores: dict):
    """
    One-call convenience function:
    Generate alerts from scores + dispatch all.
    """
    alerts = generate_alerts(scores)
    dispatch_all(alerts)
    return alerts


if __name__ == "__main__":
    # Test alert system
    test_scores = {
        "student_id": 123,
        "cara_index": 75,
        "dropout"   : 0.82,
        "burnout"   : 0.71,
        "isolation" : 0.60,
        "confusion" : 0.55,
        "drift"     : 0.40,
        "placement" : 0.30,
    }
    alerts = process_and_alert(test_scores)
    print(f"Generated {len(alerts)} alerts:")
    for a in alerts:
        print(f"  [{a['level']}] {a['message']}")