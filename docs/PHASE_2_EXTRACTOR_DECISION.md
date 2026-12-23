# Phase 2 — Extractor Decision and Real-Data Pipeline (as built)

## Decision: NFStream for model features; Zeek/Suricata as reference only

| Criterion | NFStream (measured here) | Zeek |
|---|---|---|
| Same code path for PCAP replay and live capture | Yes — `features/extraction.py` calls `NFStreamer(source=...)` for both a file and an interface name; parity is proven by `tests/test_phase2_extraction.py::test_same_pcap_same_features`. | Zeek can replay PCAPs and capture live, but its feature output (`conn.log`, protocol logs) differs from any custom flow-feature set; a second, separately maintained feature definition would be needed. |
| Statistical flow features in one place | Yes — post-mortem packet-size / inter-arrival statistics, flag counts, per-direction bytes/packets, `statistical_analysis=True` (NFStream 6.6.0, probed on a hand-built PCAP). | Zeek's `conn.log` is a different feature set; ML features usually require Zeekscript extensions (e.g. flowN), which would be a second implementation to keep in sync. |
| Install / footprint | `pip install nfstream` succeeded here: 1.7 MB wheel + `dpkt`/`cffi`/`psutil` (NFStream 6.6.0). | Not installed in this sandbox (no `zeek` binary, no sudo); therefore **no throughput/latency comparison was measured**. The comparison above is based on architecture and the NFStream measurements, and is stated as such. |
| Payload handling | Records are statistical summaries; this project stores no payloads. | Zeek logs are also metadata, but protocol payload extractors exist and would need explicit disabling. |
| Supervised daemon semantics | Weak point: NFStream is a Python library, not a restart-supervised capture daemon; idle/active timeouts trade memory against long-lived-flow splitting. The sensor therefore wraps it in a supervised container (`restart: unless-stopped`, resource limits). | Stronger as a long-running daemon with mature operational tooling. |

Conclusion: use **NFStream as the single extractor** for training and
production, because the hard requirement is identical feature computation in
both paths. Use **Suricata (and Zeek, if deployed) only as a rule-based
reference** whose alerts are compared with the model, never as the model's
feature source. If the owner later measures NFStream throughput below the
server's traffic rate in Phase 6, revisit this decision with those numbers.

## Pipeline as built

```text
PCAP file / live interface
  -> features.extraction.extract_flows (NFStreamer, statistical_analysis=True)
  -> flow_to_record (PRODUCTION_FEATURES, fixed order, statistical only)
  -> records_to_arrays / CSV via experiments/build_dataset_from_pcap.py
  -> load_csv_flows (explicit label map, dedup, time/day/scenario split)
  -> scaler / schema from the train split only
```

Labelling research path: five-tuple mapping CSV (`label_by_five_tuple`)
with unmatched records counted, never guessed. Schedule-based labelling of
CIC-IDS2017 (attack windows by day/IP) is **not** implemented as a source of
truth: it must first be validated against the corrected dataset.

## Dataset status (honest)

* Candidate: CIC-IDS2017 (UNB), PCAPs available. Published critical review:
  Liu et al., IEEE CNS 2022, documenting labelling/feature-generation errors
  and publishing a corrected dataset with fixed labelling logic.
* **Nothing was downloaded.** Published mirror sizes differ widely
  (about 8 GB in one lab guide vs. 53 GB in a Hugging Face mirror), so no
  size is asserted and no download was made without approval.
* Before any training on real data: confirm which correction applies to the
  PCAPs (not only the CSVs), confirm licence/terms, and measure agreement
  between schedule labels and corrected CSV labels. Until then, all model
  numbers in this repository come from synthetic data only.
