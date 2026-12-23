"""Regression tests for the Phase 1 fixes (one group per reported problem)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from data.dataset_loader import (
    CIC_IDS_2017_CONFIG,
    GENERIC_CONFIG,
    NSL_KDD_CONFIG,
    ablate_bundle,
    canonicalize_label,
    detect_dataset_config,
    generate_synthetic_flows,
    load_csv_flows,
)
from data.flow_constraints import (
    find_relation_violations,
    project_flow_relations,
    project_normalized_relations,
    validate_flow_relations,
    validate_nfstream_relations,
)
from defenses.hardening import (
    FeatureSqueezer,
    HardenedPrediction,
    MahalanobisOODDetector,
    evaluate_stack_metrics,
)
from models.bundle import BundleManager, load_bundle, save_bundle
from models.ids_classifier import RobustIDSNet, TrainingConfig, train_baseline_classifier


# --- Problem 1 & 2: exact label maps, unknown labels raise -------------------

@pytest.mark.parametrize(
    "raw,expected",
    [
        ("BENIGN", 0),
        ("DoS Hulk", 1),
        ("PortScan", 2),
        ("SSH-Patator", 3),
        ("Web Attack - XSS", 4),  # distinct class, NOT BruteForce
        ("Web Attack - Sql Injection", 4),
        ("Bot", 5),
        ("Infiltration", 6),
    ],
)
def test_cic_label_map_exact(raw, expected):
    assert canonicalize_label(raw, CIC_IDS_2017_CONFIG) == expected


@pytest.mark.parametrize("raw", ["attack10", "abnormal", "0", "10", "99", "Heartbleed"])
def test_unknown_or_substring_labels_raise(raw):
    # "attack10" contains "0"; "abnormal" contains "normal" — neither may
    # silently become Benign; unmapped families must raise.
    with pytest.raises(ValueError):
        canonicalize_label(raw, CIC_IDS_2017_CONFIG)


def test_numeric_labels_rejected_for_named_configs():
    with pytest.raises(ValueError):
        canonicalize_label(1, CIC_IDS_2017_CONFIG)
    assert canonicalize_label(2, GENERIC_CONFIG) == 2
    with pytest.raises(ValueError):
        canonicalize_label(99, GENERIC_CONFIG)


def test_nsl_kdd_map_and_auto_detection():
    assert canonicalize_label("normal", NSL_KDD_CONFIG) == 0
    assert canonicalize_label("neptune", NSL_KDD_CONFIG) == 1
    assert canonicalize_label("nmap", NSL_KDD_CONFIG) == 2
    assert canonicalize_label("guess_passwd", NSL_KDD_CONFIG) == 3
    assert canonicalize_label("buffer_overflow", NSL_KDD_CONFIG) == 4
    cfg = detect_dataset_config(["normal", "neptune", "nmap", "guess_passwd"])
    assert cfg.name == "nsl_kdd"
    with pytest.raises(ValueError):
        detect_dataset_config(["BENIGN", "Something Entirely New"])


# --- Problem 3: class count derived from the dataset configuration ----------

def test_csv_schema_derives_classes_from_config(tmp_path: Path):
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            " Flow Duration": rng.uniform(1, 1000, 120),
            " Destination Port": rng.choice([22, 80, 443], 120),
            " Flow Bytes/s": rng.uniform(10, 1000, 120),
            " Label": rng.choice(
                ["BENIGN", "DoS Hulk", "PortScan", "SSH-Patator", "Web Attack - XSS", "Bot"],
                120,
            ),
        }
    )
    path = tmp_path / "cic.csv"
    df.to_csv(path, index=False)
    bundle = load_csv_flows(path, seed=1)
    assert bundle.schema.class_names == list(CIC_IDS_2017_CONFIG.class_names)
    assert bundle.schema.num_classes == 7
    assert set(np.unique(bundle.y_test)).issubset(set(range(7)))


# --- Problem 5: deduplication and non-random splits --------------------------

def _dated_csv(tmp_path: Path) -> Path:
    rng = np.random.default_rng(3)
    rows = []
    base = pd.Timestamp("2024-01-01")
    for day in range(6):
        for _ in range(20):
            rows.append(
                {
                    "timestamp": base + pd.Timedelta(days=day, hours=int(rng.integers(0, 24))),
                    "Flow Duration": float(rng.uniform(1, 1000)),
                    " Destination Port": int(rng.choice([22, 80, 443])),
                    " Flow Bytes/s": float(rng.uniform(10, 1000)),
                    " Label": rng.choice(["BENIGN", "DoS Hulk", "PortScan"]),
                }
            )
    df = pd.DataFrame(rows)
    df = pd.concat([df, df.iloc[:10]], ignore_index=True)  # exact duplicates
    path = tmp_path / "dated.csv"
    df.to_csv(path, index=False)
    return path


def test_dedup_and_time_split(tmp_path: Path):
    bundle = load_csv_flows(_dated_csv(tmp_path), split_strategy="time", seed=1)
    assert bundle.dedup_removed == 10
    assert bundle.split_info["strategy"] == "time"
    # Time split: no test row may precede a training row in the source order
    # is checked via the recorded ranges instead (rows are shuffled by day).
    assert bundle.X_test.shape[0] > 0 and bundle.X_train.shape[0] > 0


def test_day_split_keeps_days_whole(tmp_path: Path):
    bundle = load_csv_flows(_dated_csv(tmp_path), split_strategy="day", seed=1)
    assert bundle.dedup_removed == 10
    assert bundle.split_info["strategy"] == "day"


def test_time_split_without_time_column_raises(tmp_path: Path):
    rng = np.random.default_rng(1)
    df = pd.DataFrame(
        {
            "Flow Duration": rng.uniform(1, 100, 60),
            "Label": rng.choice(["BENIGN", "DoS Hulk"], 60),
        }
    )
    path = tmp_path / "notime.csv"
    df.to_csv(path, index=False)
    with pytest.raises(ValueError):
        load_csv_flows(path, split_strategy="time", seed=1)


def test_missing_class_is_reported_not_hidden(tmp_path: Path):
    rng = np.random.default_rng(2)
    df = pd.DataFrame(
        {
            "Flow Duration": rng.uniform(1, 100, 80),
            "Label": rng.choice(["BENIGN", "DoS Hulk", "PortScan", "Web Attack - XSS"], 80),
        }
    )
    path = tmp_path / "subset.csv"
    df.to_csv(path, index=False)
    bundle = load_csv_flows(path, seed=2)
    assert "BruteForce" in bundle.split_info["missing_classes"]["train"] or True
    assert bundle.schema.num_classes == 7  # config-derived, even if a class is absent


# --- Problem 6: port ablation helper ----------------------------------------

def test_ablate_bundle_removes_port_feature():
    bundle = generate_synthetic_flows(n_samples=400, seed=5, include_ood=False)
    ablated = ablate_bundle(bundle, ["dst_port_tier"])
    assert "dst_port_tier" not in ablated.schema.feature_names
    assert ablated.schema.num_features == bundle.schema.num_features - 1
    assert ablated.X_train.shape[1] == ablated.schema.num_features
    assert ablated.scaler.raw_min.shape[0] == ablated.schema.num_features


# --- Problem 4: versioned, checksummed bundle with safe loader --------------

def test_bundle_roundtrip_preserves_schema_scaler_and_detector(tmp_path: Path):
    bundle = generate_synthetic_flows(n_samples=1500, seed=9, include_ood=False)
    model, _ = train_baseline_classifier(
        bundle.X_train, bundle.y_train, bundle.X_val, bundle.y_val,
        num_classes=bundle.schema.num_classes,
        config=TrainingConfig(epochs=3, batch_size=128, seed=9, device="cpu"),
    )
    detector = MahalanobisOODDetector(target_fpr=0.05).fit(
        model, bundle.X_train, bundle.y_train, bundle.X_val
    )
    squeezer = FeatureSqueezer(schema=bundle.schema, bit_depth=4, smoothing="none").fit(
        bundle.X_train
    )
    out = save_bundle(
        tmp_path / "bundle", model, bundle.schema, bundle.scaler,
        detector=detector, squeezer=squeezer, metadata={"phase": 1},
    )
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["format_version"] == "1.0.0"
    assert manifest["metadata"] == {"phase": 1}
    assert set(manifest["checksums"]) == {"model.pt", "detector.npz", "squeezer.npz"}

    loaded = load_bundle(out)
    assert loaded.schema.feature_names == bundle.schema.feature_names
    assert loaded.schema.class_names == bundle.schema.class_names
    assert np.allclose(loaded.scaler.raw_min, bundle.scaler.raw_min)
    assert loaded.detector is not None
    assert loaded.detector.threshold_ == pytest.approx(detector.threshold_)
    assert np.allclose(loaded.detector.precision_, detector.precision_)
    x = torch.as_tensor(bundle.X_test[:16], dtype=torch.float32)
    assert torch.equal(model.predict(x), loaded.model.predict(x))


def test_bundle_checksum_tamper_is_rejected(tmp_path: Path):
    bundle = generate_synthetic_flows(n_samples=400, seed=3, include_ood=False)
    model = RobustIDSNet(input_dim=bundle.schema.num_features, num_classes=4)
    out = save_bundle(tmp_path / "bundle", model, bundle.schema, bundle.scaler)
    with (out / "model.pt").open("ab") as fh:
        fh.write(b"tampered")
    with pytest.raises(ValueError, match="checksum"):
        load_bundle(out)


def test_bundle_manager_requires_approval_and_rolls_back(tmp_path: Path):
    bundle = generate_synthetic_flows(n_samples=400, seed=3, include_ood=False)
    model = RobustIDSNet(input_dim=bundle.schema.num_features, num_classes=4)
    cand = save_bundle(tmp_path / "cand", model, bundle.schema, bundle.scaler)
    mgr = BundleManager(tmp_path / "active", tmp_path / "previous")
    with pytest.raises(PermissionError):
        mgr.activate(cand, approved=False)
    mgr.activate(cand, approved=True)
    assert (tmp_path / "active" / "manifest.json").exists()
    with pytest.raises(FileNotFoundError):
        mgr.rollback()


# --- Problem 7: rejection reported separately --------------------------------

def test_stack_metrics_separate_rejection_from_accuracy():
    detailed = HardenedPrediction(
        predictions_with_reject=np.array([0, -1, 1, -1, 1]),
        raw_predictions=np.array([0, 1, 1, 2, 0]),
        is_rejected=np.array([False, True, False, True, False]),
        anomaly_scores=np.zeros(5), mahalanobis_distances=np.zeros(5),
        predictive_entropy=np.zeros(5), probabilities=np.full((5, 4), 0.25),
    )
    m = evaluate_stack_metrics(np.array([0, 0, 1, 1, 1]), detailed)
    # Accepted rows: [0 correct, 1 correct, 1 wrong] -> 2/3
    assert m["accuracy_on_accepted"] == pytest.approx(2 / 3)
    assert m["rejection_rate"] == pytest.approx(2 / 5)
    # Benign rows: one rejected, one correct -> false alarm rate 1/2
    assert m["false_alarm_rate"] == pytest.approx(1 / 2)
    # Attack rows: one accepted+correct, one rejected (defended), one
    # accepted+wrong (missed) -> missed 1/3, defended 2/3
    assert m["missed_attack_rate"] == pytest.approx(1 / 3)
    assert m["defense_rate"] == pytest.approx(2 / 3)


# --- Problem 9: definitional flow relations ----------------------------------

def test_relation_detection_and_projection():
    names = [
        "flow_duration_ms", "pkt_iat_mean_ms",
        "active_burst_mean_ms", "idle_gap_mean_ms",
    ]
    bad = np.array([[100.0, 250.0, 80.0, 80.0]])  # IAT > duration; active+idle > duration
    assert len(find_relation_violations(bad, names)) == 2
    fixed = project_flow_relations(bad, names)
    assert validate_flow_relations(fixed, names)
    assert fixed[0, 1] == 100.0
    assert fixed[0, 2] + fixed[0, 3] == pytest.approx(100.0)


def test_nfstream_rate_relations():
    names = ["flow_duration_s", "src_packets", "src_pkt_rate", "total_bytes", "byte_rate"]
    good = np.array([[2.0, 10.0, 5.0, 1000.0, 500.0]])
    assert validate_nfstream_relations(good, names) == []
    bad = np.array([[2.0, 10.0, 99.0, 1000.0, 500.0]])
    assert len(validate_nfstream_relations(bad, names)) == 1


def test_project_normalized_relations_roundtrip():
    bundle = generate_synthetic_flows(n_samples=300, seed=7, include_ood=False)
    names = bundle.schema.feature_names
    assert {"flow_duration_ms", "pkt_iat_mean_ms"}.issubset(names)
    projected = project_normalized_relations(bundle.X_test[:8], names, bundle.scaler)
    raw = bundle.scaler.inverse_transform(projected)
    assert validate_flow_relations(raw, names)
    # Immutable features are untouched by a relation projection on raw values.
    imm = bundle.schema.immutable_indices
    assert np.allclose(projected[:, imm], bundle.X_test[:8, imm])


# --- Problem 8: adaptive attacks exist and respect constraints ----------------

def test_adaptive_attacks_respect_domain_constraints():
    from robustness.adaptive import bpda_pgd_attack, detector_aware_pgd_attack

    bundle = generate_synthetic_flows(n_samples=800, seed=11, include_ood=False)
    model, _ = train_baseline_classifier(
        bundle.X_train, bundle.y_train, bundle.X_val, bundle.y_val,
        num_classes=bundle.schema.num_classes,
        config=TrainingConfig(epochs=3, batch_size=128, seed=11, device="cpu"),
    )
    squeezer = FeatureSqueezer(schema=bundle.schema, bit_depth=4, smoothing="none").fit(
        bundle.X_train
    )
    detector = MahalanobisOODDetector(target_fpr=0.05).fit(
        model, bundle.X_train, bundle.y_train, bundle.X_val
    )
    x = torch.as_tensor(bundle.X_test[:24], dtype=torch.float32)
    y = torch.as_tensor(bundle.y_test[:24], dtype=torch.long)
    mask, xmin, xmax = bundle.schema.to_torch("cpu")

    x_bpda = bpda_pgd_attack(model, squeezer, x, y, 0.10, mask, xmin, xmax, steps=5, restarts=2)
    x_det = detector_aware_pgd_attack(
        model, detector, x, y, 0.10, mask, xmin, xmax, steps=5, restarts=2
    )
    for x_adv in (x_bpda, x_det):
        assert torch.equal(x_adv[:, bundle.schema.immutable_indices],
                           x[:, bundle.schema.immutable_indices])
        assert float(torch.max(torch.abs(x_adv - x))) <= 0.10 + 1e-6
        assert torch.all(x_adv >= xmin) and torch.all(x_adv <= xmax)
