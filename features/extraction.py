"""NFStream flow extraction — the ONE feature definition set.

Training data (from PCAP files) and production traffic (from a live
interface) both go through :func:`extract_flows` and :func:`flow_to_record`,
so a feature computed at training time cannot drift from the same feature
computed on the server. Records are statistical summaries only: IP addresses
and MACs are kept in the record for five-tuple labelling during research,
but are dropped before modelling and never stored by the serving layer.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

PRODUCTION_FEATURES: List[str] = [
    "protocol",
    "ip_version",
    "dst_port",
    "flow_duration_s",
    "total_packets",
    "total_bytes",
    "src_packets",
    "dst_packets",
    "src_bytes",
    "dst_bytes",
    "src_pkt_rate",
    "dst_pkt_rate",
    "byte_rate",
    "mean_ps",
    "std_ps",
    "min_ps",
    "max_ps",
    "mean_piat_ms",
    "std_piat_ms",
    "min_piat_ms",
    "max_piat_ms",
    "src_mean_ps",
    "dst_mean_ps",
    "src_mean_piat_ms",
    "dst_mean_piat_ms",
    "src_stddev_piat_ms",
    "dst_stddev_piat_ms",
    "tcp_syn_packets",
    "tcp_ack_packets",
    "tcp_fin_packets",
    "tcp_rst_packets",
    "tcp_psh_packets",
    "tcp_urg_packets",
    "tcp_cwr_packets",
    "tcp_ece_packets",
]

_TCP_FLAG_FEATURES = [
    ("tcp_syn_packets", "bidirectional_syn_packets"),
    ("tcp_ack_packets", "bidirectional_ack_packets"),
    ("tcp_fin_packets", "bidirectional_fin_packets"),
    ("tcp_rst_packets", "bidirectional_rst_packets"),
    ("tcp_psh_packets", "bidirectional_psh_packets"),
    ("tcp_urg_packets", "bidirectional_urg_packets"),
    ("tcp_cwr_packets", "bidirectional_cwr_packets"),
    ("tcp_ece_packets", "bidirectional_ece_packets"),
]


def _num(flow, attr: str, default: float = 0.0) -> float:
    try:
        value = getattr(flow, attr)
    except Exception:
        return float(default)
    if value is None:
        return float(default)
    return float(value)


def flow_to_record(flow) -> Dict[str, object]:
    """Convert one NFStream flow into a fixed-order statistical record."""
    duration_s = _num(flow, "bidirectional_duration_ms") / 1000.0
    src_packets = _num(flow, "src2dst_packets")
    dst_packets = _num(flow, "dst2src_packets")
    total_bytes = _num(flow, "bidirectional_bytes")
    record: Dict[str, object] = {
        "protocol": _num(flow, "protocol"),
        "ip_version": _num(flow, "ip_version"),
        "dst_port": _num(flow, "dst_port"),
        "flow_duration_s": duration_s,
        "total_packets": _num(flow, "bidirectional_packets"),
        "total_bytes": total_bytes,
        "src_packets": src_packets,
        "dst_packets": dst_packets,
        "src_bytes": _num(flow, "src2dst_bytes"),
        "dst_bytes": _num(flow, "dst2src_bytes"),
        "src_pkt_rate": src_packets / duration_s if duration_s > 0 else 0.0,
        "dst_pkt_rate": dst_packets / duration_s if duration_s > 0 else 0.0,
        "byte_rate": total_bytes / duration_s if duration_s > 0 else 0.0,
        "mean_ps": _num(flow, "bidirectional_mean_ps"),
        "std_ps": _num(flow, "bidirectional_stddev_ps"),
        "min_ps": _num(flow, "bidirectional_min_ps"),
        "max_ps": _num(flow, "bidirectional_max_ps"),
        "mean_piat_ms": _num(flow, "bidirectional_mean_piat_ms"),
        "std_piat_ms": _num(flow, "bidirectional_stddev_piat_ms"),
        "min_piat_ms": _num(flow, "bidirectional_min_piat_ms"),
        "max_piat_ms": _num(flow, "bidirectional_max_piat_ms"),
        "src_mean_ps": _num(flow, "src2dst_mean_ps"),
        "dst_mean_ps": _num(flow, "dst2src_mean_ps"),
        "src_mean_piat_ms": _num(flow, "src2dst_mean_piat_ms"),
        "dst_mean_piat_ms": _num(flow, "dst2src_mean_piat_ms"),
        "src_stddev_piat_ms": _num(flow, "src2dst_stddev_piat_ms"),
        "dst_stddev_piat_ms": _num(flow, "dst2src_stddev_piat_ms"),
    }
    for target, source_attr in _TCP_FLAG_FEATURES:
        record[target] = _num(flow, source_attr)
    # Labelling keys only (research use); dropped before modelling/storage.
    record["src_ip"] = str(getattr(flow, "src_ip", ""))
    record["src_port"] = _num(flow, "src_port")
    record["dst_ip"] = str(getattr(flow, "dst_ip", ""))
    record["first_seen_ms"] = _num(flow, "bidirectional_first_seen_ms")
    return record


def extract_flows(
    source: str,
    idle_timeout: int = 120,
    active_timeout: int = 1800,
) -> List[Dict[str, object]]:
    """Extract statistical flow records from a PCAP path or live interface."""
    from nfstream import NFStreamer

    streamer = NFStreamer(
        source=source,
        statistical_analysis=True,
        idle_timeout=idle_timeout,
        active_timeout=active_timeout,
    )
    return [flow_to_record(flow) for flow in streamer]


def extract_flows_pcap(pcap_path: Union[str, Path], **kwargs) -> List[Dict[str, object]]:
    """PCAP replay through the shared extraction path."""
    return extract_flows(str(pcap_path), **kwargs)


def extract_flows_live(interface: str, **kwargs) -> List[Dict[str, object]]:
    """Live capture through the shared extraction path (sensor use)."""
    return extract_flows(interface, **kwargs)


def records_to_arrays(records: Sequence[Dict[str, object]]) -> Tuple[np.ndarray, List[str]]:
    """Stack records into a float matrix in PRODUCTION_FEATURES order."""
    if not records:
        return np.zeros((0, len(PRODUCTION_FEATURES)), dtype=np.float64), list(PRODUCTION_FEATURES)
    X = np.array(
        [[float(record[name]) for name in PRODUCTION_FEATURES] for record in records],
        dtype=np.float64,
    )
    return X, list(PRODUCTION_FEATURES)


def label_by_five_tuple(
    records: Sequence[Dict[str, object]], mapping_path: Union[str, Path]
) -> Tuple[List[Dict[str, object]], int]:
    """Attach labels from a CSV of five-tuple -> label rows.

    Columns: src_ip, src_port, dst_ip, dst_port, protocol, label.
    Records with no exact five-tuple match are returned unlabelled in the
    count only (they are excluded from the labelled list) so labelling
    coverage is always reported instead of guessed.
    """
    with Path(mapping_path).open(newline="", encoding="utf-8") as fh:
        mapping = {
            (
                row["src_ip"].strip(),
                float(row["src_port"]),
                row["dst_ip"].strip(),
                float(row["dst_port"]),
                float(row["protocol"]),
            ): row["label"].strip()
            for row in csv.DictReader(fh)
        }
    labelled: List[Dict[str, object]] = []
    unlabelled = 0
    for record in records:
        key = (
            str(record.get("src_ip", "")),
            float(record.get("src_port", 0)),
            str(record.get("dst_ip", "")),
            float(record.get("dst_port", 0)),
            float(record.get("protocol", 0)),
        )
        if key in mapping:
            labelled.append({**record, "label": mapping[key]})
        else:
            unlabelled += 1
    return labelled, unlabelled
