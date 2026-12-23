# Adversarial ML Evasion & Robustness Lab — IDS

English | [العربية](README.ar.md)

A research lab that studies adversarial evasion against tabular IDS
classifiers, and a monitor/alert-only intrusion detection service built on
top of it. The system never blocks traffic and never changes firewall
rules. Synthetic data is used for education and tests only.

## Status (honest)

* **Phases 0–5 and 7 implemented and tested** in this repository
  (label-map fixes, versioned model bundles, NFStream single-extractor
  pipeline, NN vs Random Forest vs LightGBM comparison, serving stack,
  adaptive-attack evaluation, operations guide, 5-lesson Arabic workshop).
* **Phase 6 is tooling only.** The two-week silent run on the real server
  has not been executed (no server access from this environment). See
  `docs/PHASE_6_SILENT_MODE.md`.
* No real dataset has been downloaded or labelled yet. All model numbers
  in `docs/EVALUATION_REPORT.md` come from synthetic data and are stated
  as such. ML-vs-Suricata comparison has **not** been run.

## Architecture

```text
Sensor (passive, PCAP replay supported)
  -> NFStream flow extractor (one definition set, training + production)
  -> Schema validation + preprocessing (reject on mismatch)
  -> Model bundle (classifier + Mahalanobis detector + threshold,
     scaler, schema, class names; checksummed, weights_only load)
  -> SQLite store (7-day retention, statistical features only)
  -> Telegram alerts (severity, dedup, rate limits) + login dashboard
Suricata (optional) runs alongside as a rule-based reference only.
```

## Quickstart (research lab)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
python -m pytest -q
python main.py benchmark --quick
```

## Serving (silent mode first)

```bash
cp .env.example .env   # Telegram credentials, dashboard password
docker compose up -d --build   # IDS_DRY_RUN=true by default
```

## Documentation

* `docs/PHASE_0.md` — baseline verification, plan, short design
* `docs/PHASE_2_EXTRACTOR_DECISION.md` — NFStream vs Zeek decision
* `docs/EVALUATION_REPORT.md` — honest evaluation report
* `docs/OPERATIONS.md` — operations and troubleshooting
* `docs/PHASE_6_SILENT_MODE.md` — silent-mode procedure (not yet executed)
* `workshop/` — 5-lesson Arabic workshop (synthetic data only)

## Licence

MIT — see `LICENSE`.
