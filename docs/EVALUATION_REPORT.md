# Honest Evaluation Report

Every number below comes from an actual run in this repository, with the
command that produced it. Results on synthetic data are educational only
and are not a security guarantee. Anything not measured is stated as not
measured.

Environment for all runs in this report: Python 3.11.2, torch 2.5.1+cu124
(CPU only), numpy 2.4.6, pandas 3.1.2, scikit-learn 1.9.1, LightGBM 4.7.0,
NFStream 6.6.0, 2 vCPU / 3.8 GiB sandbox (not the target server).

## Phase 0 — baseline verification

Commands:

```bash
python -m pytest -v                     # 22 passed in 13.53 s
python main.py benchmark --quick --output-dir /tmp/phase0_quick_out --seed 42   # 11 s
python main.py benchmark --output-dir /tmp/phase0_full_out --seed 42              # 53 s
```

The full rerun reproduces the committed configuration but is **not
bit-for-bit reproducible**: adversarial metrics differ by up to 2.0 pp
(Full Stack PGD @0.10: committed 0.7650 vs rerun 0.7450). All ten reported
problems were confirmed; see `docs/PHASE_0.md`.

## Phase 1 — fixes

`python -m pytest -q` — 52 tests pass (22 original + 30 new regression
tests in `tests/test_phase1_fixes.py` covering each reported problem).

## Phase 2 — single extractor

`python -m pytest tests/test_phase2_extraction.py -q` — 4 tests pass:
NFStream 6.6.0 extracts 2 flows from a hand-built 8-packet PCAP, the same
PCAP yields identical features on repeat extraction, and the
`rate == count / duration` relations hold. Zeek was **not** benchmarked
(no Zeek binary in this sandbox); the NFStream recommendation is justified
architecturally and documented in `docs/PHASE_2_EXTRACTOR_DECISION.md`.
No CIC-IDS2017 download was made.

## Phase 3 — model comparison (synthetic only, 6000 samples, seed 42)

Command: `python -m experiments.compare_models --samples 6000 --epochs 25`

| Model | Accuracy | Macro F1 | PR-AUC (Benign / DoS / PortScan / BruteForce) |
|---|---|---|---|
| RobustIDSNet | 0.9817 | 0.9806 | 0.9987 / 0.9998 / 1.0000 / 0.9902 |
| RandomForest | 0.9833 | 0.9819 | 0.9976 / 0.9990 / 1.0000 / 0.9814 |
| LightGBM | 0.9867 | 0.9855 | 0.9983 / 0.9993 / 1.0000 / 0.9879 |

LightGBM was marginally best on synthetic data (by 0.4 pp macro F1 over
the neural network). All three are close because the synthetic classes are
well separated — this does **not** predict real-traffic behaviour.
Port ablation (Random Forest without `dst_port_tier`): macro F1 changes by
**-0.0008** on synthetic data, i.e. no measurable port memorisation in the
synthetic set. A real-data ablation is still required.

## Phase 5 — adaptive attacks (synthetic only, 3000 samples, 10 epochs, ε=0.10)

Command: `python -m experiments.evaluate_adaptive --samples 3000 --epochs 10`

| Attack | Accuracy on accepted | Rejection rate | Missed attack rate | False-alarm rate* |
|---|---|---|---|---|
| Non-adaptive PGD on PGD-AT + stack | 0.6175 | 0.2200 | 0.2209 | 0.6113 |
| BPDA through the squeezer | 0.5941 | 0.2117 | 0.2507 | 0.6377 |
| Detector-aware (score minimisation) | 0.7306 | 0.0100 | 0.1821 | 0.3849 |

\* False-alarm rate here is computed on adversarially perturbed Benign
samples, so it is expected to be high; it is not the clean-data false-alarm
rate. Honest reading: adaptive attacks materially change the picture —
the detector-aware attack almost eliminates rejection (1.0% vs 22.0%),
while accepted accuracy stays well below clean levels. The stack's
defence rate must not be quoted as accuracy.

## Phase 6 — calibration demonstration (synthetic only)

Command: `python -m experiments.calibrate_threshold --samples 4000 --epochs 10 --benign-flows-per-day 20000`

Even at the 99.9th percentile of Benign scores, the estimated false-alarm
rate is 56/day at 20,000 benign flows/day — above the <10/day target.
Meeting <10/day at that volume would need a false-alarm rate below
0.05%. **The false-alarms/day on the real server is unmeasured**: the
two-week silent run has not been executed (no server access from this
sandbox). Threshold choice on real traffic remains an open, measured
decision, not an assumption.

## Not measured (stated plainly)

* ML vs Suricata agreement/disagreement — Suricata was not run here.
* CPU / memory / detection latency / drop rate at the target traffic
  volume — Phase 6 open items.
* Reboot recovery — compose restart policy is configured, not observed.
* Real-data accuracy, per-class results, or robustness — no real dataset
  has been downloaded or labelled yet.

## Acceptance criteria status

* Same PCAP -> same features in training and production: **proven** by
  `test_same_pcap_same_features` (single shared extractor).
* Per-class precision/recall/F1 + PR-AUC + confusion matrix: **delivered**
  (`reports/phase3_comparison.json`), synthetic only.
* False alarms/day < 10 on server traffic: **open** (Phase 6).
* CPU/memory/latency/drop rate at expected volume: **open** (Phase 6).
* Recovery after reboot: **open** (Phase 6).
* Does the model outperform Suricata or add value alongside it? **Unknown**
  — Suricata comparison has not been run. Do not claim otherwise.
