"""Production flow-feature extraction (single code path for training and live use)."""

from features.extraction import (
    PRODUCTION_FEATURES,
    extract_flows,
    extract_flows_live,
    extract_flows_pcap,
    flow_to_record,
    label_by_five_tuple,
    records_to_arrays,
)
from features.pcap import write_test_pcap

__all__ = [
    "PRODUCTION_FEATURES",
    "extract_flows",
    "extract_flows_live",
    "extract_flows_pcap",
    "flow_to_record",
    "label_by_five_tuple",
    "records_to_arrays",
    "write_test_pcap",
]
