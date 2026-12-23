"""Evaluate defenses against adaptive attacks (Phase 5, synthetic only).

Non-adaptive PGD is generated against the bare classifier; BPDA optimises
through the feature squeezer and the detector-aware attack optimises the
classification loss while minimising the detector score. All attacks are
domain-masked, bounded, and use multiple restarts. Rejection is reported
separately from accuracy. Synthetic data only — no real-server attacks.

Usage:
    python -m experiments.evaluate_adaptive --samples 3000 --epochs 10 \
        --out reports/phase5_adaptive.json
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
from sklearn.metrics import accuracy_score, f1_score

from data.dataset_loader import generate_synthetic_flows
from defenses.hardening import (
    FeatureSqueezer,
    HardenedIDSStack,
    MahalanobisOODDetector,
    PGDATConfig,
    evaluate_stack_metrics,
    train_pgd_adversarial,
)
from models.ids_classifier import TrainingConfig, train_baseline_classifier
from robustness.adaptive import bpda_pgd_attack, detector_aware_pgd_attack
from robustness.gradient_eval import pgd_attack


def _acc(model, X, y):
    with torch.no_grad():
        preds = model.predict(torch.as_tensor(X, dtype=torch.float32)).numpy()
    return float(accuracy_score(y, preds)), float(f1_score(y, preds, average="macro", zero_division=0))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=3000)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--eps", type=float, default=0.10)
    parser.add_argument("--pgd-steps", type=int, default=10)
    parser.add_argument("--restarts", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="reports/phase5_adaptive.json")
    args = parser.parse_args(argv)

    started = time.time()
    bundle = generate_synthetic_flows(n_samples=args.samples, seed=args.seed)
    schema = bundle.schema
    mask, xmin, xmax = schema.to_torch("cpu")
    X_test, y_test = bundle.X_test, bundle.y_test
    x = torch.as_tensor(X_test, dtype=torch.float32)
    y = torch.as_tensor(y_test, dtype=torch.long)

    baseline, _ = train_baseline_classifier(
        bundle.X_train, bundle.y_train, bundle.X_val, bundle.y_val,
        num_classes=schema.num_classes,
        config=TrainingConfig(epochs=args.epochs, batch_size=128, seed=args.seed, device="cpu"),
    )
    pgdat, _ = train_pgd_adversarial(
        bundle.X_train, bundle.y_train, bundle.X_val, bundle.y_val, schema=schema,
        config=PGDATConfig(epochs=args.epochs, batch_size=128, seed=args.seed, device="cpu",
                           pgd_steps=8, warmup_epochs=2, patience=99),
    )
    squeezer = FeatureSqueezer(schema=schema, bit_depth=4, smoothing="none").fit(bundle.X_train)
    detector = MahalanobisOODDetector(target_fpr=0.04).fit(
        pgdat, bundle.X_train, bundle.y_train, bundle.X_val
    )
    stack = HardenedIDSStack(model=pgdat, detector=detector, squeezer=squeezer)

    clean_acc, clean_f1 = _acc(baseline, X_test, y_test)
    results = {
        "clean_baseline": {"accuracy": clean_acc, "macro_f1": clean_f1},
        "non_adaptive_pgd_on_baseline": {
            "accuracy": _acc(baseline, pgd_attack(
                baseline, x, y, args.eps, mask, xmin, xmax, steps=args.pgd_steps,
                seed=args.seed).numpy(), y_test)[0]
        },
        "non_adaptive_pgd_on_pgdat_then_stack": {},
    }
    x_pgdat = pgd_attack(pgdat, x, y, args.eps, mask, xmin, xmax, steps=args.pgd_steps, seed=args.seed).numpy()
    results["non_adaptive_pgd_on_pgdat_then_stack"]["pgdat_only_accuracy"] = _acc(pgdat, x_pgdat, y_test)[0]
    results["non_adaptive_pgd_on_pgdat_then_stack"]["stack"] = evaluate_stack_metrics(
        y_test, stack.predict_detailed(x_pgdat)
    )

    x_bpda = bpda_pgd_attack(
        pgdat, squeezer, x, y, args.eps, mask, xmin, xmax,
        steps=args.pgd_steps, restarts=args.restarts, seed=args.seed,
    ).numpy()
    results["bpda_through_squeezer_stack"] = evaluate_stack_metrics(
        y_test, stack.predict_detailed(x_bpda)
    )

    x_det = detector_aware_pgd_attack(
        pgdat, detector, x, y, args.eps, mask, xmin, xmax,
        steps=args.pgd_steps, restarts=args.restarts, seed=args.seed,
    ).numpy()
    results["detector_aware_stack"] = evaluate_stack_metrics(
        y_test, stack.predict_detailed(x_det)
    )

    payload = {
        "command": " ".join([sys.executable, "-m", "experiments.evaluate_adaptive", *sys.argv[1:]]),
        "python": platform.python_version(),
        "dataset": "synthetic (educational only)",
        "eps": args.eps, "pgd_steps": args.pgd_steps, "restarts": args.restarts,
        "elapsed_seconds": round(time.time() - started, 1),
        "results": results,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {out} in {payload['elapsed_seconds']}s")
    for name, value in results.items():
        print(f"  {name}: {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
