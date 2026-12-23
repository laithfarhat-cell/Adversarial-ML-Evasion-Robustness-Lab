"""Sensor: PCAP replay or live capture -> inference -> store -> alerts.

Passive only. The sensor never blocks traffic and never changes firewall
rules. ``dry_run`` (silent mode) stores predictions but sends no alerts.
Run as:

    python -m serving.sensor --bundle-dir bundles/active --db data/ids.db \
        --pcap replay.pcap --dry-run
    python -m serving.sensor --bundle-dir bundles/active --db data/ids.db \
        --interface eth0 --dry-run
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Union

from features.extraction import extract_flows_live, extract_flows_pcap
from serving.alerts import AlertManager
from serving.inference import InferenceService, SchemaMismatchError
from serving.store import Store


def process_records(
    records: List[Dict],
    inference: InferenceService,
    store: Store,
    alerts: Optional[AlertManager] = None,
    purge_after: bool = True,
) -> Dict[str, int]:
    """Run pre-extracted records through inference, storage, and alerting."""
    stats = {"flows": 0, "predicted": 0, "alerts_sent": 0, "dropped": 0, "rejected": 0}
    started = time.monotonic()
    for record in records:
        stats["flows"] += 1
        features = {
            name: float(record[name]) for name in inference._feature_names if name in record
        }
        try:
            prediction = inference.predict(features)
        except (SchemaMismatchError, ValueError):
            stats["dropped"] += 1
            store.record_metric("dropped_flows", 1)
            continue
        store.insert_prediction(prediction)
        stats["predicted"] += 1
        if prediction["rejected"]:
            stats["rejected"] += 1
        if alerts is not None:
            decision = alerts.evaluate(prediction)
            if decision is not None and decision.delivered:
                stats["alerts_sent"] += 1
    store.record_metric("latency_ms", (time.monotonic() - started) * 1000.0 / max(stats["flows"], 1))
    if purge_after:
        store.purge()
    return stats


def process_pcap(
    pcap_path: Union[str, Path],
    inference: InferenceService,
    store: Store,
    alerts: Optional[AlertManager] = None,
) -> Dict[str, int]:
    return process_records(extract_flows_pcap(pcap_path), inference, store, alerts)


def process_live(
    interface: str,
    inference: InferenceService,
    store: Store,
    alerts: Optional[AlertManager] = None,
) -> Dict[str, int]:
    return process_records(extract_flows_live(interface), inference, store, alerts)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-dir", default=os.environ.get("IDS_BUNDLE_DIR", "bundles/active"))
    parser.add_argument("--db", default=os.environ.get("IDS_DB", "data/ids.db"))
    parser.add_argument("--pcap", default=None, help="PCAP replay file (offline mode).")
    parser.add_argument("--interface", default=os.environ.get("IDS_INTERFACE", "eth0"))
    parser.add_argument("--dry-run", action="store_true", default=os.environ.get("IDS_DRY_RUN", "true").lower() == "true")
    parser.add_argument("--retention-days", type=int, default=int(os.environ.get("IDS_RETENTION_DAYS", "7")))
    args = parser.parse_args(argv)

    inference = InferenceService(args.bundle_dir)
    store = Store(args.db, retention_days=args.retention_days)
    alerts = AlertManager(store, sender=None, dry_run=args.dry_run)
    if args.dry_run:
        print("Silent mode (dry run): predictions are stored, no alerts are sent.")
    try:
        if args.pcap:
            stats = process_pcap(args.pcap, inference, store, alerts)
        else:
            stats = process_live(args.interface, inference, store, alerts)
    finally:
        store.close()
    print(stats)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
