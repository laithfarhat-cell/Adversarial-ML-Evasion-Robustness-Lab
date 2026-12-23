"""SQLite storage for predictions, alerts, feedback, and health metrics.

Statistical flow features only — no packet payloads and no IP addresses.
Retention is enforced by :meth:`Store.purge` (default 7 days, owner-confirmed).
Operator feedback (correct / false alarm) is stored for review only; it is
never used to train a model.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional

_SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    features_json TEXT NOT NULL,
    predicted_label TEXT NOT NULL,
    probability REAL NOT NULL,
    anomaly_score REAL,
    threshold REAL,
    rejected INTEGER NOT NULL DEFAULT 0,
    reason TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    severity TEXT NOT NULL,
    predicted_label TEXT NOT NULL,
    anomaly_score REAL,
    reason TEXT NOT NULL DEFAULT '',
    dedup_key TEXT NOT NULL DEFAULT '',
    delivered INTEGER NOT NULL DEFAULT 0,
    dry_run INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    alert_id INTEGER NOT NULL,
    verdict TEXT NOT NULL CHECK (verdict IN ('correct', 'false_alarm'))
);
CREATE TABLE IF NOT EXISTS metrics (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    kind TEXT NOT NULL,
    value REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_predictions_ts ON predictions(ts);
CREATE INDEX IF NOT EXISTS idx_alerts_ts ON alerts(ts);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Store:
    def __init__(self, path: str | Path, retention_days: int = 7):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.retention_days = int(retention_days)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock, self._conn:
            self._conn.executescript(_SCHEMA)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def insert_prediction(self, record: Dict) -> int:
        with self._lock, self._conn:
            cur = self._conn.execute(
                "INSERT INTO predictions (ts, features_json, predicted_label, probability,"
                " anomaly_score, threshold, rejected, reason) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    record.get("ts", _now()),
                    json.dumps(record["features"], sort_keys=True),
                    record["predicted_label"],
                    float(record["probability"]),
                    record.get("anomaly_score"),
                    record.get("threshold"),
                    1 if record.get("rejected") else 0,
                    record.get("reason", ""),
                ),
            )
            return int(cur.lastrowid)

    def insert_alert(self, alert: Dict) -> int:
        with self._lock, self._conn:
            cur = self._conn.execute(
                "INSERT INTO alerts (ts, severity, predicted_label, anomaly_score, reason,"
                " dedup_key, delivered, dry_run) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    alert.get("ts", _now()),
                    alert["severity"],
                    alert["predicted_label"],
                    alert.get("anomaly_score"),
                    alert.get("reason", ""),
                    alert.get("dedup_key", ""),
                    1 if alert.get("delivered") else 0,
                    1 if alert.get("dry_run") else 0,
                ),
            )
            return int(cur.lastrowid)

    def record_metric(self, kind: str, value: float) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO metrics (ts, kind, value) VALUES (?, ?, ?)",
                (_now(), kind, float(value)),
            )

    def count_alerts_since(self, since_iso: str, dedup_key: Optional[str] = None) -> int:
        query = "SELECT COUNT(*) FROM alerts WHERE ts > ?"
        params: list = [since_iso]
        if dedup_key is not None:
            query += " AND dedup_key = ?"
            params.append(dedup_key)
        with self._lock:
            return int(self._conn.execute(query, params).fetchone()[0])

    def list_alerts(self, limit: int = 100) -> List[Dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM alerts ORDER BY id DESC LIMIT ?", (int(limit),)
            ).fetchall()
        return [dict(row) for row in rows]

    def add_feedback(self, alert_id: int, verdict: str) -> int:
        if verdict not in {"correct", "false_alarm"}:
            raise ValueError(f"Unknown verdict {verdict!r}.")
        with self._lock, self._conn:
            cur = self._conn.execute(
                "INSERT INTO feedback (ts, alert_id, verdict) VALUES (?, ?, ?)",
                (_now(), int(alert_id), verdict),
            )
            return int(cur.lastrowid)

    def health(self) -> Dict:
        cutoff_24h = (datetime.now(timezone.utc) - timedelta(hours=24)).isoformat(timespec="seconds")
        with self._lock:
            last_prediction = self._conn.execute(
                "SELECT MAX(ts) FROM predictions"
            ).fetchone()[0]
            counts = dict(
                self._conn.execute(
                    "SELECT severity, COUNT(*) FROM alerts WHERE ts > ? GROUP BY severity",
                    (cutoff_24h,),
                ).fetchall()
            )
            metric_rows = self._conn.execute(
                "SELECT kind, AVG(value), MAX(ts) FROM metrics GROUP BY kind"
            ).fetchall()
        return {
            "last_prediction_ts": last_prediction,
            "alerts_last_24h": {k: int(v) for k, v in counts.items()},
            "metrics": {row[0]: float(row[1]) for row in metric_rows},
        }

    def purge(self, retention_days: Optional[int] = None) -> Dict[str, int]:
        """Delete rows older than the retention period from every table."""
        days = self.retention_days if retention_days is None else int(retention_days)
        cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat(timespec="seconds")
        removed: Dict[str, int] = {}
        with self._lock, self._conn:
            for table in ("predictions", "alerts", "feedback", "metrics"):
                cur = self._conn.execute(f"DELETE FROM {table} WHERE ts < ?", (cutoff,))
                removed[table] = int(cur.rowcount)
        return removed
