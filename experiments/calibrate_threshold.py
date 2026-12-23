"""Threshold calibration from labelled, held-out data (Phase 6 tooling).

Sweeps the Mahalanobis detector threshold and reports, for each candidate:
false-alarm rate on Benign flows, missed-attack rate on non-Benign flows,
and an estimated false alarms/day for a given benign flows/day volume.
The estimate is arithmetic on measured rates — it is not a server
measurement until the silent-mode run (docs/PHASE_6_SILENT_MODE.md) is done.

Usage:
    python -m experiments.calibrate_threshold --samples 4000 --epochs 10 \
        --benign-flows-per-day 20000 --out reports/phase6_calibration.json
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

from data.dataset_loader import generate_synthetic_flows
from defenses.hardening import MahalanobisOODDetector
from models.ids_classifier import TrainingConfig, train_baseline_classifier


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=4000)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--benign-flows-per-day", type=float, default=20_000.0)
    parser.add_argument("--out", default="reports/phase6_calibration.json")
    args = parser.parse_args(argv)

    started = time.time()
    bundle = generate_synthetic_flows(n_samples=args.samples, seed=args.seed)
    model, _ = train_baseline_classifier(
        bundle.X_train, bundle.y_train, bundle.X_val, bundle.y_val,
        num_classes=bundle.schema.num_classes,
        config=TrainingConfig(epochs=args.epochs, batch_size=128, seed=args.seed, device="cpu"),
    )
    detector = MahalanobisOODDetector(target_fpr=0.04).fit(
        model, bundle.X_train, bundle.y_train, bundle.X_val
    )
    scores = detector.anomaly_score(model, bundle.X_test)
    preds = model.predict(torch.as_tensor(bundle.X_test, dtype=torch.float32)).numpy()
    is_benign = bundle.y_test == 0
    sweep = []
    for quantile in (0.90, 0.95, 0.98, 0.99, 0.995, 0.999):
        threshold = float(np.quantile(scores[is_benign], quantile))
        rejected = scores > threshold
        sweep.append(
            {
                "benign_score_quantile": quantile,
                "threshold": threshold,
                "false_alarm_rate_on_benign": float(np.mean(rejected[is_benign])),
                "estimated_false_alarms_per_day": float(
                    np.mean(rejected[is_benign]) * args.benign_flows_per_day
                ),
                "missed_attack_rate": float(
                    np.mean(~rejected[~is_benign] & (preds[~is_benign] != bundle.y_test[~is_benign]))
                ),
                "rejection_rate_overall": float(np.mean(rejected)),
            }
        )
    payload = {
        "command": " ".join([sys.executable, "-m", "experiments.calibrate_threshold", *sys.argv[1:]]),
        "python": platform.python_version(),
        "dataset": "synthetic (demonstration only; NOT server traffic)",
        "fitted_threshold_target_fpr": detector.threshold_,
        "benign_flows_per_day_assumed": args.benign_flows_per_day,
        "elapsed_seconds": round(time.time() - started, 1),
        "sweep": sweep,
        "note": "Estimated false alarms/day assume the benign score distribution "
                "matches the test split. Real values require the 2-week silent run.",
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {out}")
    for row in sweep:
        print(f"  q={row['benign_score_quantile']}: threshold={row['threshold']:.3f} "
              f"false_alarms/day~{row['estimated_false_alarms_per_day']:.0f} "
              f"missed={row['missed_attack_rate']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
