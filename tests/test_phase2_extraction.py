"""Phase 2: one extractor, one feature definition set (PCAP -> features)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from data.flow_constraints import validate_nfstream_relations
from features.extraction import (
    PRODUCTION_FEATURES,
    extract_flows_pcap,
    label_by_five_tuple,
    records_to_arrays,
)
from features.pcap import sample_packets, write_test_pcap


@pytest.fixture(scope="module")
def sample_pcap(tmp_path_factory) -> Path:
    return write_test_pcap(tmp_path_factory.mktemp("pcap") / "sample.pcap", sample_packets())


def test_extract_two_flows_with_expected_statistics(sample_pcap: Path):
    records = extract_flows_pcap(sample_pcap)
    assert len(records) == 2
    udp = next(r for r in records if r["protocol"] == 17)
    tcp = next(r for r in records if r["protocol"] == 6)
    assert udp["total_packets"] == 3 and udp["src_packets"] == 2 and udp["dst_packets"] == 1
    assert udp["dst_port"] == 53
    assert tcp["total_packets"] == 5 and tcp["tcp_syn_packets"] >= 1
    assert tcp["flow_duration_s"] == pytest.approx(0.399, abs=0.01)
    assert all(name in records[0] for name in PRODUCTION_FEATURES)


def test_same_pcap_same_features(sample_pcap: Path):
    """Acceptance criterion: training and production paths agree by construction."""
    first = extract_flows_pcap(sample_pcap)
    second = extract_flows_pcap(sample_pcap)
    assert first == second
    X1, names1 = records_to_arrays(first)
    X2, names2 = records_to_arrays(second)
    assert names1 == names2 == PRODUCTION_FEATURES
    assert np.array_equal(X1, X2)
    assert X1.shape == (2, len(PRODUCTION_FEATURES))


def test_rate_relations_hold_on_extracted_flows(sample_pcap: Path):
    records = extract_flows_pcap(sample_pcap)
    X, names = records_to_arrays(records)
    assert validate_nfstream_relations(X, names) == []


def test_five_tuple_labelling_reports_unmatched(sample_pcap: Path, tmp_path: Path):
    mapping = tmp_path / "labels.csv"
    mapping.write_text(
        "src_ip,src_port,dst_ip,dst_port,protocol,label\n"
        "10.0.0.1,50000,8.8.8.8,53,17,BENIGN\n",
        encoding="utf-8",
    )
    labelled, unlabelled = label_by_five_tuple(extract_flows_pcap(sample_pcap), mapping)
    assert len(labelled) == 1 and labelled[0]["label"] == "BENIGN"
    assert unlabelled == 1
