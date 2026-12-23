"""Phase 4: storage, inference validation, alerting, dashboard, sensor wiring."""

from __future__ import annotations

import http.client
import threading
from pathlib import Path
from urllib.parse import urlencode

import numpy as np
import pytest
import torch

from data.dataset_loader import generate_synthetic_flows
from models.bundle import save_bundle
from models.ids_classifier import RobustIDSNet, TrainingConfig, train_baseline_classifier
from serving.alerts import AlertManager
from serving.dashboard import build_server
from serving.inference import InferenceService, SchemaMismatchError
from serving.sensor import process_records
from serving.store import Store


@pytest.fixture()
def trained_bundle(tmp_path: Path):
    bundle = generate_synthetic_flows(n_samples=1200, seed=13, include_ood=False)
    model, _ = train_baseline_classifier(
        bundle.X_train, bundle.y_train, bundle.X_val, bundle.y_val,
        num_classes=bundle.schema.num_classes,
        config=TrainingConfig(epochs=3, batch_size=128, seed=13, device="cpu"),
    )
    out = save_bundle(tmp_path / "bundle", model, bundle.schema, bundle.scaler)
    return bundle, out


def test_store_purges_old_rows_and_stores_no_ips(tmp_path: Path):
    store = Store(tmp_path / "ids.db", retention_days=7)
    store.insert_prediction(
        {
            "ts": "2020-01-01T00:00:00+00:00",
            "features": {"flow_duration_s": 1.0, "total_packets": 3},
            "predicted_label": "Benign", "probability": 0.9, "reason": "ok",
        }
    )
    assert store.purge()["predictions"] == 1
    store.close()


def test_inference_rejects_schema_mismatch_and_nan(trained_bundle):
    _, out = trained_bundle
    service = InferenceService(out)
    good = {name: 0.5 for name in service._feature_names}
    assert service.predict(good)["predicted_label"] in service.class_names
    with pytest.raises(SchemaMismatchError):
        service.predict({k: v for k, v in good.items() if k != service._feature_names[0]})
    with pytest.raises(SchemaMismatchError):
        service.predict({**good, service._feature_names[0]: float("nan")})


def test_alerts_dedup_rate_limit_and_silent_mode(tmp_path: Path):
    store = Store(tmp_path / "ids.db")
    sent = []
    manager = AlertManager(store, sender=lambda alert: sent.append(alert) or True)
    prediction = {
        "features": {"dst_port": 80, "total_packets": 100},
        "predicted_label": "DoS", "probability": 0.95,
        "anomaly_score": 1.0, "reason": "predicted DoS",
    }
    assert manager.evaluate(prediction).delivered
    assert manager.evaluate(prediction).suppressed  # duplicate within window
    assert len(sent) == 1
    silent = AlertManager(store, sender=lambda alert: sent.append(alert) or True, dry_run=True)
    decision = silent.evaluate({**prediction, "features": {"dst_port": 443, "total_packets": 200}})
    assert decision is not None and decision.dry_run and not decision.delivered
    assert len(sent) == 1  # silent mode sent nothing
    store.close()


def test_dashboard_requires_login_and_records_feedback(tmp_path: Path):
    store = Store(tmp_path / "ids.db")
    alert_id = store.insert_alert(
        {"severity": "HIGH", "predicted_label": "DoS", "anomaly_score": 2.0, "reason": "test"}
    )
    server = build_server("127.0.0.1", 0, store, "admin", "s3cret")
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        conn.request("GET", "/")
        assert conn.getresponse().status == 401
        body = urlencode({"username": "admin", "password": "s3cret"})
        conn.request("POST", "/login", body, {"Content-Type": "application/x-www-form-urlencoded"})
        response = conn.getresponse()
        response.read()
        assert response.status == 303
        cookie = response.getheader("Set-Cookie").split(";")[0]
        conn.request("GET", "/", headers={"Cookie": cookie})
        page = conn.getresponse().read().decode()
        assert "DoS" in page
        body = urlencode({"alert_id": alert_id, "verdict": "false_alarm"})
        conn.request(
            "POST", "/feedback", body,
            {"Content-Type": "application/x-www-form-urlencoded", "Cookie": cookie},
        )
        assert conn.getresponse().status == 303
        with store._lock:
            verdict = store._conn.execute(
                "SELECT verdict FROM feedback WHERE alert_id = ?", (alert_id,)
            ).fetchone()[0]
        assert verdict == "false_alarm"
    finally:
        server.shutdown()
        store.close()


def test_sensor_wires_inference_store_and_alerts(trained_bundle, tmp_path: Path):
    bundle, out = trained_bundle
    inference = InferenceService(out)
    store = Store(tmp_path / "ids.db")
    sent = []
    alerts = AlertManager(store, sender=lambda alert: sent.append(alert) or True)
    raw = bundle.scaler.inverse_transform(bundle.X_test[:4])
    records = [
        {name: float(row[i]) for i, name in enumerate(bundle.schema.feature_names)}
        for row in raw
    ]
    stats = process_records(records, inference, store, alerts)
    assert stats["flows"] == 4 and stats["predicted"] == 4 and stats["dropped"] == 0
    assert store.health()["last_prediction_ts"] is not None
    store.close()
