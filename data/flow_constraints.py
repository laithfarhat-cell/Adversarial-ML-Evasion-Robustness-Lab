"""Cross-feature relation checks for network flows.

Per-coordinate bounds and an L_inf ball are not enough: a perturbed vector
can stay inside every box while becoming physically impossible (for example
a mean inter-arrival time larger than the flow duration, or active plus idle
time larger than the flow duration). This module provides:

* ``validate_flow_relations`` / ``find_relation_violations`` for RAW feature
  arrays (physical units, as produced by a flow extractor).
* ``project_flow_relations`` — a deterministic projection that enforces
  the two relations above by clipping / proportional rescaling.
* ``project_normalized_relations`` — the same projection through a
  DomainBoundedScaler, for use on normalised model inputs.

Scope, stated honestly: only relations that are *definitionally* true for
the synthetic schema are enforced here. General rate relations of the form
``rate = count / duration`` require count features that the current
synthetic schema does not contain; they are enforced for the production
(NFStream) feature set by ``validate_nfstream_relations`` below and remain
theoretical for the synthetic schema. No relation is enforced that the
generator itself violates by construction without first projecting.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np


def _index(feature_names: Sequence[str], name: str) -> int:
    return feature_names.index(name)


def find_relation_violations(
    x_raw: np.ndarray, feature_names: Sequence[str]
) -> List[Dict[str, object]]:
    """Return one record per sample violating a definitional relation."""
    X = np.asarray(x_raw, dtype=np.float64)
    violations: List[Dict[str, object]] = []
    if X.ndim != 2 or X.shape[1] != len(feature_names):
        raise ValueError(
            f"x_raw has shape {X.shape} but {len(feature_names)} feature names given."
        )
    names = list(feature_names)
    if "pkt_iat_mean_ms" in names and "flow_duration_ms" in names:
        iat = _index(names, "pkt_iat_mean_ms")
        dur = _index(names, "flow_duration_ms")
        bad = np.where(X[:, iat] > X[:, dur])[0]
        for i in bad:
            violations.append(
                {
                    "row": int(i),
                    "relation": "pkt_iat_mean_ms <= flow_duration_ms",
                    "value": float(X[i, iat]),
                    "limit": float(X[i, dur]),
                }
            )
    if (
        "active_burst_mean_ms" in names
        and "idle_gap_mean_ms" in names
        and "flow_duration_ms" in names
    ):
        act = _index(names, "active_burst_mean_ms")
        idle = _index(names, "idle_gap_mean_ms")
        dur = _index(names, "flow_duration_ms")
        bad = np.where(X[:, act] + X[:, idle] > X[:, dur] * (1.0 + 1e-6) + 1e-9)[0]
        for i in bad:
            violations.append(
                {
                    "row": int(i),
                    "relation": "active_burst_mean_ms + idle_gap_mean_ms <= flow_duration_ms",
                    "value": float(X[i, act] + X[i, idle]),
                    "limit": float(X[i, dur]),
                }
            )
    return violations


def validate_flow_relations(x_raw: np.ndarray, feature_names: Sequence[str]) -> bool:
    """True when no definitional relation is violated."""
    return not find_relation_violations(x_raw, feature_names)


def project_flow_relations(
    x_raw: np.ndarray, feature_names: Sequence[str]
) -> np.ndarray:
    """Project raw features onto the definitional-relation set.

    Enforces ``pkt_iat_mean_ms <= flow_duration_ms`` by clipping, and
    ``active_burst_mean_ms + idle_gap_mean_ms <= flow_duration_ms`` by
    proportional rescaling. Features not involved are returned unchanged.
    """
    X = np.array(x_raw, dtype=np.float64, copy=True)
    names = list(feature_names)
    if "pkt_iat_mean_ms" in names and "flow_duration_ms" in names:
        iat = _index(names, "pkt_iat_mean_ms")
        dur = _index(names, "flow_duration_ms")
        X[:, iat] = np.minimum(X[:, iat], X[:, dur])
    if (
        "active_burst_mean_ms" in names
        and "idle_gap_mean_ms" in names
        and "flow_duration_ms" in names
    ):
        act = _index(names, "active_burst_mean_ms")
        idle = _index(names, "idle_gap_mean_ms")
        dur = _index(names, "flow_duration_ms")
        total = X[:, act] + X[:, idle]
        over = total > X[:, dur]
        if np.any(over):
            factor = np.where(over, X[:, dur] / np.maximum(total, 1e-12), 1.0)
            X[:, act] = X[:, act] * factor
            X[:, idle] = X[:, idle] * factor
    return X


def project_normalized_relations(
    x_norm: np.ndarray, feature_names: Sequence[str], scaler
) -> np.ndarray:
    """Project normalised inputs onto the relation set via ``scaler``."""
    raw = scaler.inverse_transform(np.asarray(x_norm, dtype=np.float32))
    return scaler.transform(project_flow_relations(raw, feature_names))


# ---------------------------------------------------------------------------
# Production (NFStream) relations: rate = count / duration.
# Expected feature names (see features/extraction.py):
#   flow_duration_s, src_packets, dst_packets, src_bytes, dst_bytes
# The derived rates are checked for consistency, not recomputed silently.
# ---------------------------------------------------------------------------

NFSTREAM_RATE_RELATIONS: Tuple[Tuple[str, str, str], ...] = (
    # (rate feature, count feature, duration feature)
    ("src_pkt_rate", "src_packets", "flow_duration_s"),
    ("dst_pkt_rate", "dst_packets", "flow_duration_s"),
    ("byte_rate", "total_bytes", "flow_duration_s"),
)


def validate_nfstream_relations(
    x_raw: np.ndarray, feature_names: Sequence[str], rtol: float = 1e-3
) -> List[Dict[str, object]]:
    """Check ``rate == count / duration`` for every relation that is present.

    Returns one record per violated relation per row. A zero duration with
    a non-zero count is always a violation.
    """
    X = np.asarray(x_raw, dtype=np.float64)
    names = list(feature_names)
    problems: List[Dict[str, object]] = []
    for rate_name, count_name, duration_name in NFSTREAM_RATE_RELATIONS:
        if not {rate_name, count_name, duration_name}.issubset(names):
            continue
        r, c, d = (
            _index(names, rate_name),
            _index(names, count_name),
            _index(names, duration_name),
        )
        expected = np.where(X[:, d] > 0, X[:, c] / np.maximum(X[:, d], 1e-12), 0.0)
        bad = np.where(
            (X[:, d] <= 0) & (X[:, c] != 0)
            | (X[:, d] > 0) & ~np.isclose(X[:, r], expected, rtol=rtol, atol=1e-9)
        )[0]
        for i in bad:
            problems.append(
                {
                    "row": int(i),
                    "relation": f"{rate_name} == {count_name} / {duration_name}",
                    "value": float(X[i, r]),
                    "expected": float(expected[i]),
                }
            )
    return problems
