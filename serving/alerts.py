"""Alerting: severity, deduplication, rate limiting, Telegram delivery.

Monitor/alert only. Alerts carry the minimum detail needed (severity,
predicted label, anomaly score, packet/byte counts, duration, timestamp) —
no IP addresses and no payloads. In silent/dry-run mode nothing is sent.
"""

from __future__ import annotations

import json
import os
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Callable, Dict, List, Optional

from serving.store import Store

Sender = Callable[[Dict], bool]


@dataclass
class AlertDecision:
    severity: str
    dedup_key: str
    reason: str
    delivered: bool = False
    dry_run: bool = False
    suppressed: bool = False
    suppression_reason: str = ""


class TelegramSender:
    """Send alerts via the Telegram Bot API using environment credentials.

    Credentials are read from the environment at construction time and are
    never written to code, logs, or the database.
    """

    def __init__(self, token: Optional[str] = None, chat_id: Optional[str] = None):
        self.token = token or os.environ.get("TELEGRAM_BOT_TOKEN", "")
        self.chat_id = chat_id or os.environ.get("TELEGRAM_CHAT_ID", "")
        if not self.token or not self.chat_id:
            raise ValueError(
                "Telegram credentials missing: set TELEGRAM_BOT_TOKEN and "
                "TELEGRAM_CHAT_ID in the environment (.env.example)."
            )

    def __call__(self, alert: Dict) -> bool:
        text = (
            f"[{alert['severity']}] IDS alert: {alert['predicted_label']}\n"
            f"anomaly_score={alert.get('anomaly_score')}\n"
            f"reason: {alert.get('reason', '')}"
        )
        payload = json.dumps({"chat_id": self.chat_id, "text": text}).encode("utf-8")
        request = urllib.request.Request(
            f"https://api.telegram.org/bot{self.token}/sendMessage",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=10) as response:
            return 200 <= response.status < 300


class AlertManager:
    def __init__(
        self,
        store: Store,
        sender: Optional[Sender] = None,
        dedup_window_s: int = 300,
        max_per_minute: int = 5,
        max_per_hour: int = 20,
        dry_run: bool = False,
    ):
        self.store = store
        self.sender = sender
        self.dedup_window_s = int(dedup_window_s)
        self.max_per_minute = int(max_per_minute)
        self.max_per_hour = int(max_per_hour)
        self.dry_run = bool(dry_run)

    def _severity(self, prediction: Dict) -> Optional[str]:
        if prediction.get("rejected"):
            return "MEDIUM"  # anomaly / unknown, not a confirmed attack class
        if prediction["predicted_label"] == self._benign_label(prediction):
            return None
        return "HIGH" if prediction["probability"] >= 0.8 else "MEDIUM"

    @staticmethod
    def _benign_label(prediction: Dict) -> str:
        # Class index 0 is Benign in every dataset configuration used here.
        return "Benign"

    def evaluate(self, prediction: Dict) -> Optional[AlertDecision]:
        """Decide whether a prediction becomes an alert; send if appropriate."""
        severity = self._severity(prediction)
        if severity is None:
            return None
        features = prediction.get("features", {})
        dedup_key = (
            f"{prediction['predicted_label']}|"
            f"{int(features.get('dst_port', 0))}|"
            f"{int(features.get('total_packets', 0)) // 10}"
        )
        now = datetime.now(timezone.utc)
        if self.store.count_alerts_since(
            (now - timedelta(seconds=self.dedup_window_s)).isoformat(timespec="seconds"),
            dedup_key=dedup_key,
        ):
            return AlertDecision(
                severity=severity, dedup_key=dedup_key, reason=prediction["reason"],
                suppressed=True, suppression_reason="duplicate within dedup window",
            )
        if self.store.count_alerts_since(
            (now - timedelta(minutes=1)).isoformat(timespec="seconds")
        ) >= self.max_per_minute:
            return AlertDecision(
                severity=severity, dedup_key=dedup_key, reason=prediction["reason"],
                suppressed=True, suppression_reason="per-minute rate limit",
            )
        if self.store.count_alerts_since(
            (now - timedelta(hours=1)).isoformat(timespec="seconds")
        ) >= self.max_per_hour:
            return AlertDecision(
                severity=severity, dedup_key=dedup_key, reason=prediction["reason"],
                suppressed=True, suppression_reason="per-hour rate limit",
            )
        alert = {
            "ts": now.isoformat(timespec="seconds"),
            "severity": severity,
            "predicted_label": prediction["predicted_label"],
            "anomaly_score": prediction.get("anomaly_score"),
            "reason": prediction["reason"],
            "dedup_key": dedup_key,
            "dry_run": self.dry_run,
        }
        delivered = False
        if not self.dry_run and self.sender is not None:
            delivered = bool(self.sender(alert))
        alert["delivered"] = delivered
        self.store.insert_alert(alert)
        return AlertDecision(
            severity=severity, dedup_key=dedup_key, reason=prediction["reason"],
            delivered=delivered, dry_run=self.dry_run,
        )
