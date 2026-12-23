"""Versioned, checksummed model bundles with a safe loader.

A bundle is a directory containing:

* ``manifest.json`` — format version, model architecture, schema, scaler
  parameters, class names, detector parameters and threshold, and the
  SHA-256 checksum of every other file.
* ``model.pt`` — tensor state dict only (``torch.load(..., weights_only=True)``
  on load; no pickle of arbitrary Python objects).
* ``detector.npz`` — Mahalanobis detector arrays (means, precisions,
  standardisation statistics, threshold, mixture weights).
* ``squeezer.npz`` — optional feature-squeezer reference bank + parameters.

Loading verifies every checksum and reconstructs schema/scaler/detector
from plain JSON/NPZ data, so a bundle is self-describing without the
training code path. ``BundleManager`` enforces manual promotion with
explicit approval and one-step rollback.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Union

import numpy as np
import torch

from data.dataset_loader import DomainBoundedScaler, DomainFeatureSchema
from defenses.hardening import FeatureSqueezer, MahalanobisOODDetector
from models.ids_classifier import RobustIDSNet

BUNDLE_FORMAT_VERSION = "1.0.0"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


@dataclass
class LoadedBundle:
    """Everything needed for inference, reconstructed from a bundle directory."""

    model: RobustIDSNet
    schema: DomainFeatureSchema
    scaler: DomainBoundedScaler
    detector: Optional[MahalanobisOODDetector] = None
    squeezer: Optional[FeatureSqueezer] = None
    manifest: Dict = field(default_factory=dict)
    bundle_dir: Path = Path(".")


def save_bundle(
    bundle_dir: Union[str, Path],
    model: RobustIDSNet,
    schema: DomainFeatureSchema,
    scaler: DomainBoundedScaler,
    detector: Optional[MahalanobisOODDetector] = None,
    squeezer: Optional[FeatureSqueezer] = None,
    metadata: Optional[Dict] = None,
) -> Path:
    """Write a complete, versioned, checksummed bundle directory."""
    out = Path(bundle_dir)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    torch.save(model.state_dict(), out / "model.pt")

    if detector is not None:
        if not detector._fitted:
            raise ValueError("Detector must be fitted before saving a bundle.")
        np.savez(
            out / "detector.npz",
            class_means=detector.class_means_,
            precision=detector.precision_,
            input_means=detector.input_means_,
            input_precision=detector.input_precision_,
            z_penult_mu=np.array(detector._z_stats["penult"][0]),
            z_penult_sd=np.array(detector._z_stats["penult"][1]),
            z_input_mu=np.array(detector._z_stats["input"][0]),
            z_input_sd=np.array(detector._z_stats["input"][1]),
            z_entropy_mu=np.array(detector._z_stats["entropy"][0]),
            z_entropy_sd=np.array(detector._z_stats["entropy"][1]),
            threshold=np.array(detector.threshold_),
            target_fpr=np.array(detector.target_fpr),
            penultimate_weight=np.array(detector.penultimate_weight),
            input_manifold_weight=np.array(detector.input_manifold_weight),
            entropy_weight=np.array(detector.entropy_weight),
        )

    if squeezer is not None:
        if squeezer._ref_all is None or squeezer._ref_mut_u is None:
            raise ValueError("Squeezer must be fitted before saving a bundle.")
        np.savez(
            out / "squeezer.npz",
            ref_all=squeezer._ref_all,
            ref_mut_u=squeezer._ref_mut_u,
            bit_depth=np.array(squeezer.bit_depth),
            smoothing=np.array(squeezer.smoothing),
            gaussian_sigma=np.array(squeezer.gaussian_sigma),
            smooth_blend=np.array(squeezer.smooth_blend),
            median_k=np.array(squeezer.median_k),
            max_ref_samples=np.array(squeezer.max_ref_samples),
        )

    manifest: Dict = {
        "format_version": BUNDLE_FORMAT_VERSION,
        "model": {
            "input_dim": model.input_dim,
            "hidden_dims": list(model.hidden_dims),
            "num_classes": model.num_classes,
            "dropout": model.dropout,
            "negative_slope": model.negative_slope,
        },
        "schema": {
            "feature_names": list(schema.feature_names),
            "mutability_mask": schema.mutability_mask.tolist(),
            "x_min": schema.x_min.tolist(),
            "x_max": schema.x_max.tolist(),
            "raw_min": schema.raw_min.tolist(),
            "raw_max": schema.raw_max.tolist(),
            "class_names": list(schema.class_names),
            "descriptions": list(schema.descriptions or []),
            "log_mask": scaler.log_mask.tolist(),
        },
        "detector": (
            {"present": True, "target_fpr": detector.target_fpr}
            if detector is not None
            else {"present": False}
        ),
        "squeezer": {"present": squeezer is not None},
        "metadata": _jsonable(metadata or {}),
    }
    manifest["checksums"] = {
        name: _sha256(out / name)
        for name in ("model.pt", "detector.npz", "squeezer.npz")
        if (out / name).exists()
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return out


def _verify_checksums(bundle_dir: Path, manifest: Dict) -> None:
    for name, expected in manifest.get("checksums", {}).items():
        path = bundle_dir / name
        if not path.exists():
            raise FileNotFoundError(f"Bundle file missing: {path}")
        if _sha256(path) != expected:
            raise ValueError(f"Bundle checksum mismatch for {name}; refusing to load.")


def load_bundle(
    bundle_dir: Union[str, Path],
    device: Union[str, torch.device] = "cpu",
) -> LoadedBundle:
    """Load a bundle safely (checksum verification + weights_only=True)."""
    bundle_dir = Path(bundle_dir)
    manifest_path = bundle_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"No manifest.json in bundle directory: {bundle_dir}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("format_version") != BUNDLE_FORMAT_VERSION:
        raise ValueError(
            f"Unsupported bundle format_version={manifest.get('format_version')!r}; "
            f"expected {BUNDLE_FORMAT_VERSION!r}."
        )
    _verify_checksums(bundle_dir, manifest)

    spec = manifest["schema"]
    schema = DomainFeatureSchema(
        feature_names=list(spec["feature_names"]),
        mutability_mask=np.asarray(spec["mutability_mask"], dtype=np.float32),
        x_min=np.asarray(spec["x_min"], dtype=np.float32),
        x_max=np.asarray(spec["x_max"], dtype=np.float32),
        raw_min=np.asarray(spec["raw_min"], dtype=np.float32),
        raw_max=np.asarray(spec["raw_max"], dtype=np.float32),
        class_names=list(spec["class_names"]),
        descriptions=list(spec["descriptions"]) or None,
    )
    scaler = DomainBoundedScaler(
        raw_min=np.asarray(spec["raw_min"], dtype=np.float64),
        raw_max=np.asarray(spec["raw_max"], dtype=np.float64),
        log_mask=np.asarray(spec["log_mask"], dtype=bool),
    ).fit()

    model_spec = manifest["model"]
    model = RobustIDSNet(
        input_dim=model_spec["input_dim"],
        hidden_dims=tuple(model_spec["hidden_dims"]),
        num_classes=model_spec["num_classes"],
        dropout=model_spec["dropout"],
        negative_slope=model_spec.get("negative_slope", 0.1),
    )
    state = torch.load(bundle_dir / "model.pt", map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()

    detector = None
    if manifest.get("detector", {}).get("present"):
        data = np.load(bundle_dir / "detector.npz")
        detector = MahalanobisOODDetector(
            target_fpr=float(data["target_fpr"]),
            penultimate_weight=float(data["penultimate_weight"]),
            input_manifold_weight=float(data["input_manifold_weight"]),
            entropy_weight=float(data["entropy_weight"]),
        )
        detector.class_means_ = data["class_means"]
        detector.precision_ = data["precision"]
        detector.input_means_ = data["input_means"]
        detector.input_precision_ = data["input_precision"]
        detector._z_stats = {
            "penult": (float(data["z_penult_mu"]), float(data["z_penult_sd"])),
            "input": (float(data["z_input_mu"]), float(data["z_input_sd"])),
            "entropy": (float(data["z_entropy_mu"]), float(data["z_entropy_sd"])),
        }
        detector.threshold_ = float(data["threshold"])
        detector._fitted = True

    squeezer = None
    if manifest.get("squeezer", {}).get("present"):
        data = np.load(bundle_dir / "squeezer.npz")
        squeezer = FeatureSqueezer(
            schema=schema,
            bit_depth=int(data["bit_depth"]),
            smoothing=str(data["smoothing"]),
            gaussian_sigma=float(data["gaussian_sigma"]),
            smooth_blend=float(data["smooth_blend"]),
            median_k=int(data["median_k"]),
            max_ref_samples=int(data["max_ref_samples"]),
        )
        squeezer._ref_all = data["ref_all"]
        squeezer._ref_mut_u = data["ref_mut_u"]

    return LoadedBundle(
        model=model, schema=schema, scaler=scaler, detector=detector,
        squeezer=squeezer, manifest=manifest, bundle_dir=bundle_dir,
    )


class BundleManager:
    """Manual promotion with explicit approval and one-step rollback.

    ``activate`` refuses to run without ``approved=True`` so a retraining
    pipeline can never silently replace the production bundle. Feedback
    (correct / false-alarm labels) is never used as training input here.
    """

    def __init__(self, active_dir: Union[str, Path], previous_dir: Union[str, Path]):
        self.active_dir = Path(active_dir)
        self.previous_dir = Path(previous_dir)

    def activate(self, candidate_dir: Union[str, Path], approved: bool = False) -> Path:
        if not approved:
            raise PermissionError(
                "Bundle promotion requires explicit approval (approved=True)."
            )
        candidate = Path(candidate_dir)
        load_bundle(candidate)  # validate before swapping anything
        if self.active_dir.exists():
            if self.previous_dir.exists():
                shutil.rmtree(self.previous_dir)
            shutil.move(str(self.active_dir), str(self.previous_dir))
        shutil.copytree(candidate, self.active_dir)
        return self.active_dir

    def rollback(self) -> Path:
        if not self.previous_dir.exists():
            raise FileNotFoundError("No previous bundle to roll back to.")
        if self.active_dir.exists():
            shutil.rmtree(self.active_dir)
        shutil.move(str(self.previous_dir), str(self.active_dir))
        return self.active_dir
