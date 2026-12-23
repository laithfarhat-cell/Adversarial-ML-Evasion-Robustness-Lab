"""Train a production model bundle from a PCAP-derived flow CSV.

    python -m experiments.train_production_bundle --csv flows.csv \
        --out bundles/candidate --epochs 25

The CSV must have been built by ``experiments.build_dataset_from_pcap``
(one feature column per PRODUCTION_FEATURES entry plus ``Label``). Labels
use the explicit dataset maps; the split is time-based when a timestamp
column is present, otherwise random (explicitly reported). Promotion of
the resulting bundle requires ``BundleManager.activate(..., approved=True)``.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

from data.dataset_loader import load_csv_flows
from defenses.hardening import FeatureSqueezer, MahalanobisOODDetector
from models.bundle import save_bundle
from models.ids_classifier import TrainingConfig, train_baseline_classifier


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split", default="auto", choices=["auto", "random", "time", "day"])
    args = parser.parse_args(argv)

    split = "time" if args.split == "auto" else args.split
    try:
        bundle = load_csv_flows(args.csv, split_strategy=split, seed=args.seed)
    except ValueError as exc:
        if "time_col" in str(exc) or "requires" in str(exc):
            print(f"Time split unavailable ({exc}); falling back to explicit random split.")
            bundle = load_csv_flows(args.csv, split_strategy="random", seed=args.seed)
        else:
            raise
    print("split_info:", json.dumps(bundle.split_info, indent=2))

    model, history = train_baseline_classifier(
        bundle.X_train, bundle.y_train, bundle.X_val, bundle.y_val,
        num_classes=bundle.schema.num_classes,
        config=TrainingConfig(epochs=args.epochs, batch_size=128, seed=args.seed, device="cpu"),
    )
    detector = MahalanobisOODDetector(target_fpr=0.04).fit(
        model, bundle.X_train, bundle.y_train, bundle.X_val
    )
    squeezer = FeatureSqueezer(schema=bundle.schema, bit_depth=4, smoothing="none").fit(bundle.X_train)
    save_bundle(
        args.out, model, bundle.schema, bundle.scaler,
        detector=detector, squeezer=squeezer,
        metadata={
            "command": " ".join([sys.executable, "-m", "experiments.train_production_bundle", *sys.argv[1:]]),
            "python": platform.python_version(),
            "csv": str(args.csv),
            "best_epoch": history.best_epoch,
            "best_val_loss": history.best_val_loss,
            "split_info": bundle.split_info,
        },
    )
    print(f"Bundle written to {args.out} (not promoted; approval required).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
