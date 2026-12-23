# Operations and Troubleshooting Guide

This guide covers the deployed IDS (monitor/alert only). The system never
blocks traffic and never changes firewall rules. Feedback from the
dashboard is for review only and never triggers automatic retraining.

## Deployment

```bash
cp .env.example .env          # fill in Telegram token, chat id, dashboard password
docker compose up -d --build
docker compose --profile suricata up -d --build   # optional reference engine
```

Start with `IDS_DRY_RUN=true` (silent mode). Only set it to `false` after
the two-week silent run and threshold calibration
(see `docs/PHASE_6_SILENT_MODE.md`).

## Daily checks

```bash
docker compose ps
docker compose logs --tail=100 ids dashboard
# Dashboard health (localhost only, via SSH tunnel):
curl -u admin:CHANGE_ME http://127.0.0.1:8080/health
```

Healthy signals: predictions keep arriving (last_prediction_ts is recent),
dropped_flows stays near zero, latency_ms is stable. A sensor that has not
predicted for a long time is a failure, not a quiet day.

## Common problems

| Symptom | Likely cause | Action |
|---|---|---|
| Sensor container restarts in a loop | Bundle missing or checksum mismatch; capture privileges | `docker compose logs ids`; verify `bundles/active/manifest.json` and checksums; confirm `cap_add: NET_RAW` |
| Dashboard returns 401 on everything | `DASHBOARD_USER`/`DASHBOARD_PASSWORD` unset or wrong | Set both in `.env`, recreate the container |
| No Telegram alerts, but predictions stored | `IDS_DRY_RUN=true` (silent mode) or missing token/chat id | Confirm the flag; check `TELEGRAM_BOT_TOKEN`/`TELEGRAM_CHAT_ID` |
| Alerts arrive but only duplicates are suppressed | Dedup window / rate limits working as configured | Expected; raise `max_per_hour` only if real alerts are being dropped |
| Storage grows beyond 7 days | `Store.purge` not running / retention env changed | Sensor purges on each run; check `IDS_RETENTION_DAYS=7` |
| Model predictions are all one class after a promotion | Bad bundle promoted | Roll back: `BundleManager.rollback()` (previous bundle is kept) |

## Model promotion and rollback

Promotion is manual and approval-gated:

```python
from models.bundle import BundleManager
BundleManager("bundles/active", "bundles/previous").activate(
    "bundles/candidate", approved=True
)
# Roll back:
BundleManager("bundles/active", "bundles/previous").rollback()
```

`activate` validates the candidate bundle (checksums + `weights_only`
load) before swapping anything. Never promote a bundle trained on data
that was also used for threshold calibration.

## Backups and recovery

* `bundles/` (active + previous) and the `ids-data` volume are the only
  state that matters. Back them up together.
* After a server reboot, containers restart automatically
  (`restart: unless-stopped`). Verify predictions resume; do not assume it
  until observed (Phase 6 open item).
