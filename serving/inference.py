"""Inference service: bundle loading, strict schema validation, prediction.

Rejects any input that does not match the bundle's schema exactly (same
feature names, finite values) and any flow violating the definitional
rate relations for the production feature set. Predictions include a
human-readable reason; no payloads are ever handled here.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Optional, Union

import numpy as np
import torch

from models.bundle import LoadedBundle, load_bundle


class SchemaMismatchError(ValueError):
    """Raised when an input does not match the bundle schema."""


class InferenceService:
    def __init__(self, bundle: Union[LoadedBundle, str, Path]):
        self.bundle = bundle if isinstance(bundle, LoadedBundle) else load_bundle(bundle)
        self._feature_names = list(self.bundle.schema.feature_names)

    @property
    def class_names(self):
        return list(self.bundle.schema.class_names)

    def validate_input(self, features: Dict[str, float]) -> np.ndarray:
        """Return a raw feature vector, or raise SchemaMismatchError."""
        missing = [name for name in self._feature_names if name not in features]
        extra = [name for name in features if name not in self._feature_names]
        if missing or extra:
            raise SchemaMismatchError(
                f"Input does not match bundle schema: missing={missing} extra={extra}"
            )
        values = []
        for name in self._feature_names:
            try:
                value = float(features[name])
            except (TypeError, ValueError) as exc:
                raise SchemaMismatchError(f"Feature {name!r} is not numeric.") from exc
            if not math.isfinite(value):
                raise SchemaMismatchError(f"Feature {name!r} is not finite.")
            values.append(value)
        raw = np.array([values], dtype=np.float32)
        # Production rate relations (rate == count / duration) when present.
        if {"src_pkt_rate", "src_packets", "flow_duration_s"}.issubset(self._feature_names):
            from data.flow_constraints import validate_nfstream_relations

            problems = validate_nfstream_relations(raw, self._feature_names)
            if problems:
                raise SchemaMismatchError(f"Flow violates rate relations: {problems[0]}")
        return raw

    def predict(self, features: Dict[str, float]) -> Dict:
        raw = self.validate_input(features)
        x_norm = self.bundle.scaler.transform(raw)
        bundle = self.bundle
        rejected = False
        anomaly_score = None
        threshold = None
        if bundle.detector is not None:
            anomaly_score = float(bundle.detector.anomaly_score(bundle.model, x_norm)[0])
            threshold = float(bundle.detector.threshold_)
            rejected = anomaly_score > threshold
        x_cls = (
            bundle.squeezer.transform_numpy(x_norm) if bundle.squeezer is not None else x_norm
        )
        with torch.no_grad():
            probs = bundle.model.predict_proba(
                torch.as_tensor(x_cls, dtype=torch.float32)
            )[0].numpy()
        index = int(np.argmax(probs))
        label = self.class_names[index]
        if rejected:
            reason = (
                f"rejected: anomaly score {anomaly_score:.3f} > threshold "
                f"{threshold:.3f} (predicted {label} with p={probs[index]:.2f})"
            )
        else:
            reason = f"predicted {label} with p={probs[index]:.2f}"
        return {
            "features": {name: float(features[name]) for name in self._feature_names},
            "predicted_label": label,
            "probability": float(probs[index]),
            "probabilities": {name: float(p) for name, p in zip(self.class_names, probs)},
            "anomaly_score": anomaly_score,
            "threshold": threshold,
            "rejected": rejected,
            "reason": reason,
        }
