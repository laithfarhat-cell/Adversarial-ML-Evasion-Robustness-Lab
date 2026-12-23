# Phase 6 — Silent Mode and Threshold Tuning (NOT EXECUTED on the real server)

Status: **tooling built and demonstrated on synthetic data only.** This
sandbox has no access to the monitored server, so the two-week silent run
cannot be performed here. Nothing in this phase claims a measured
false-alarm rate on real traffic.

## What was built

* `serving.sensor` with `--dry-run` (silent mode): predictions are stored,
  alerts are evaluated but never sent (`AlertManager(dry_run=True)`).
* `Store.purge` with the owner-confirmed 7-day retention.
* `experiments/calibrate_threshold.py`: threshold sweep reporting
  false-alarm rate, missed-attack rate, and estimated false alarms/day for
  an assumed benign flows/day volume (demonstrated on synthetic data).

## Procedure for the owner (on the server)

1. Deploy with `IDS_DRY_RUN=true` and run for **two weeks**. Keep Suricata
   running alongside (reference only).
2. Daily: check `Store.health()` — last prediction time, dropped flows,
   latency. A sensor that stopped predicting is a failure, not a quiet day.
3. Review stored predictions against Suricata `eve.json` alerts: where the
   two agree, where the model fires alone, where Suricata fires alone.
   Assume the collected "normal" traffic is **not** clean until this review
   is done; flows matching Suricata attack rules must be excluded from
   threshold calibration.
4. Calibrate on the held-out (never used for training or calibration)
   server data with `experiments/calibrate_threshold.py`, choosing the
   threshold that meets the false-alarm budget while stating what the
   system misses at that threshold.
5. Only then set `IDS_DRY_RUN=false`, enable Telegram, and move to Phase 7.
   Keep the previous bundle available for rollback (`BundleManager`).

## Acceptance items still open after this phase

* False alarms/day on server traffic (target < 10/day, with the missed
  attacks at that threshold stated).
* Measured CPU, memory, detection latency, and drop rate at the expected
  traffic volume (small server: 1–2 vCPU, 2–4 GiB, <100 Mbps).
* Recovery after a server reboot (compose `restart: unless-stopped` is
  configured, but must be observed in practice).
