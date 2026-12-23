"""Compare the neural network with Random Forest and LightGBM (Phase 3).

Synthetic data only (educational mode). Reports per-class precision /
recall / F1, one-vs-rest PR-AUC, and the confusion matrix for every model,
plus a with/without ``dst_port_tier`` ablation for Random Forest. The
chosen model is whichever scores best on the held-out test split by macro
F1, with PR-AUC reported alongside — no model is pre-selected.

Usage:
    python -m experiments.compare_models --samples 6000 --epochs 25 \
        --out reports/phase3_comparison.json
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from data.dataset_loader import ablate_bundle, generate_synthetic_flows
from models.ids_classifier import TrainingConfig, evaluate_classifier, train_baseline_classifier


def _sklearn_metrics(y_true, y_pred, y_proba, class_names):
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(len(class_names))), zero_division=0
    )
    pr_auc = {}
    for c, name in enumerate(class_names):
        binary = (np.asarray(y_true) == c).astype(int)
        if binary.sum() == 0 or binary.sum() == len(binary):
            pr_auc[name] = None  # undefined: class absent from the test split
        else:
            pr_auc[name] = float(average_precision_score(binary, y_proba[:, c]))
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "per_class": {
            name: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
                "pr_auc": pr_auc[name],
            }
            for i, name in enumerate(class_names)
        },
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=list(range(len(class_names)))).tolist(),
        "class_names": list(class_names),
    }


def _nn_proba(model, X):
    import torch

    model.eval()
    with torch.no_grad():
        probs = []
        for i in range(0, len(X), 512):
            probs.append(
                model.predict_proba(torch.as_tensor(X[i:i + 512], dtype=torch.float32)).numpy()
            )
    return np.concatenate(probs)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=6000)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="reports/phase3_comparison.json")
    args = parser.parse_args(argv)

    started = time.time()
    bundle = generate_synthetic_flows(n_samples=args.samples, seed=args.seed)
    names = bundle.schema.class_names
    results = {}

    model, _ = train_baseline_classifier(
        bundle.X_train, bundle.y_train, bundle.X_val, bundle.y_val,
        num_classes=bundle.schema.num_classes,
        config=TrainingConfig(epochs=args.epochs, batch_size=128, seed=args.seed, device="cpu"),
    )
    proba = _nn_proba(model, bundle.X_test)
    results["RobustIDSNet"] = _sklearn_metrics(
        bundle.y_test, np.argmax(proba, axis=1), proba, names
    )

    rf = RandomForestClassifier(
        n_estimators=300, class_weight="balanced_subsample", n_jobs=2,
        random_state=args.seed, min_samples_leaf=2,
    ).fit(bundle.X_train, bundle.y_train)
    results["RandomForest"] = _sklearn_metrics(
        bundle.y_test, rf.predict(bundle.X_test), rf.predict_proba(bundle.X_test), names
    )

    try:
        import lightgbm as lgb

        lgbm = lgb.LGBMClassifier(
            n_estimators=300, num_leaves=31, learning_rate=0.05,
            class_weight="balanced", random_state=args.seed, verbose=-1,
        ).fit(bundle.X_train, bundle.y_train)
        results["LightGBM"] = _sklearn_metrics(
            bundle.y_test, lgbm.predict(bundle.X_test), lgbm.predict_proba(bundle.X_test), names
        )
    except Exception as exc:  # noqa: BLE001 - report, do not hide the failure
        results["LightGBM"] = {"error": f"{type(exc).__name__}: {exc}"}

    # Port ablation: same Random Forest, identical rows, dst_port_tier removed.
    ablated = ablate_bundle(bundle, ["dst_port_tier"])
    rf_abl = RandomForestClassifier(
        n_estimators=300, class_weight="balanced_subsample", n_jobs=2,
        random_state=args.seed, min_samples_leaf=2,
    ).fit(ablated.X_train, ablated.y_train)
    results["RandomForest_without_dst_port_tier"] = _sklearn_metrics(
        ablated.y_test, rf_abl.predict(ablated.X_test),
        rf_abl.predict_proba(ablated.X_test), names
    )
    results["port_ablation_delta_macro_f1"] = (
        results["RandomForest_without_dst_port_tier"]["macro_f1"]
        - results["RandomForest"]["macro_f1"]
    )

    scored = {
        k: v["macro_f1"] for k, v in results.items()
        if isinstance(v, dict) and "macro_f1" in v
    }
    payload = {
        "command": " ".join([sys.executable, "-m", "experiments.compare_models", *sys.argv[1:]]),
        "python": platform.python_version(),
        "dataset": "synthetic (educational only — not real traffic)",
        "n_samples": args.samples,
        "seed": args.seed,
        "elapsed_seconds": round(time.time() - started, 1),
        "best_by_macro_f1": max(scored, key=scored.get) if scored else None,
        "results": results,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {out}; best by macro F1: {payload['best_by_macro_f1']}")
    for name, value in results.items():
        if isinstance(value, dict) and "macro_f1" in value:
            print(f"  {name}: accuracy={value['accuracy']:.4f} macro_f1={value['macro_f1']:.4f}")
        else:
            print(f"  {name}: {value}")
    print(f"  port ablation delta (macro F1): {results['port_ablation_delta_macro_f1']:+.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
