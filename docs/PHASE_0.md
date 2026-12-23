# Phase 0 — Baseline Run, Problem Verification, Plan and Short Design

Status: **Phase 0 only.** No bug was fixed, no model was retrained, no server was
touched, and no attack was run. This report stops here and waits for approval
before Phase 1.

Repository base: commit `7baa64f70d9cea3e3ba964c5b709040fbab63e0f` of `main`
(branch `arena/0312ef17-adversarial-ml-evasion-robustn`).

## 1. Environment actually used for this run

| Item | Value |
|---|---|
| Host | Arena sandbox (not the user's production server) |
| OS / kernel | Linux 6.1.158, x86_64 |
| CPU / memory / disk | 2 vCPU, 3.8 GiB RAM, 21 GiB disk (20 GiB free) |
| Python | 3.11.2 (system), isolated `.venv` created for this run only |
| Docker | Not available (`docker: command not found`) |
| PyTorch | 2.5.1+cu124 (CPU-only use; `cuda_available=False`), installed from
  PyPI into the sandbox `.venv` only after owner approval. Supporting
  versions in the run: numpy 2.4.6, pandas 3.1.2, scikit-learn 1.9.1,
  pytest 9.2.0. |

Owner decisions recorded (see §8): written permission to monitor: **yes**;
alert channel: **Telegram**; server profile: **small** (1–2 vCPU, 2–4 GiB,
<100 Mbps); retention: **7 days** (not the 30-day placeholder); licence:
**MIT** confirmed. Still unconfirmed: the exact interface name and the exact
service list. The small profile and 7-day retention make SQLite the default
storage choice (see §7).

## 2. Commands run and what they showed

```bash
git status --short --branch; git log --oneline -5; git ls-files
.venv/bin/pip install "numpy>=1.24" "pandas>=2.0" "scikit-learn>=1.3" \
    "scipy>=1.11" "matplotlib>=3.7" "rich>=13.5" "pytest>=7.4"
.venv/bin/python -m py_compile data/dataset_loader.py models/ids_classifier.py \
    defenses/hardening.py robustness/gradient_eval.py \
    benchmarks/robustness_curves.py train_baseline.py main.py tests/test_robustness.py
.venv/bin/python -m pytest --collect-only -q
# After owner approval of the PyPI download (see §8):
.venv/bin/pip install "torch==2.5.1"  # + pinned nvidia-* / triton dependencies
.venv/bin/python -m pytest -v
.venv/bin/python main.py benchmark --quick --output-dir /tmp/phase0_quick_out --seed 42
.venv/bin/python main.py benchmark --output-dir /tmp/phase0_full_out --seed 42
```

Results:

- `py_compile`: **OK** for all 8 Python files.
- Initial `pytest --collect-only` failed at import
  (`ModuleNotFoundError: No module named 'torch'`); after the approved
  PyTorch install, collection found **22 items** (9 test functions; one
  parametrised 2×6=12, one 3×1) and the full suite ran: **22 passed in
  13.53 s** (exit 0). The suite passes on the current code — it simply does
  not test any of the ten problems in §4.
- `--quick` benchmark: exit 0 in **11 s** (3000 samples, 15 epochs).
- Full benchmark rerun: exit 0 in **53 s** with the same `config` block as
  the committed JSON. **It is not bit-for-bit reproducible:** clean accuracy
  differs by at most 0.58 pp, but adversarial numbers differ by up to
  **2.0 pp** (Full Stack PGD @0.10: committed 0.7650, rerun 0.7450; baseline
  robust macro F1 @0.10: 0.2811 vs 0.2594). The committed results are
  plausible but were produced in an unrecorded environment (no commit,
  Python/PyTorch versions, or command in the JSON — finding A1), so the
  exact original run cannot be replayed. All Phase 1+ reports must record
  the environment and command alongside every number.
- All downloads were **PyPI into the sandbox `.venv` only**. The CPU PyTorch
  index was probed and is **unreachable** from this sandbox (TLS reset to
  `download.pytorch.org`); the PyPI `torch` wheel (906.5 MB, 2.5.1) plus
  pinned `nvidia-*`/`triton` dependencies were installed only after the
  owner approved that download. The production server was not touched.

## 3. Verification method for the ten reported problems

Each problem was checked in source and, where possible, executed without
PyTorch. For problem 1 the exact `_canonicalize_label` and
`_LABEL_KEYWORD_MAP` definitions were extracted from
`data/dataset_loader.py` with `ast` and executed in isolation (stubbing only
`np.integer` and typing names). All other checks are `grep`/source reads quoted
below. Nothing was edited to make a check pass.

## 4. The ten problems — verdicts

### 1. Substring matching and `"0"` as a Benign keyword — CONFIRMED

`data/dataset_loader.py:712-716` maps `("benign", "normal", "0") -> 0`, and
`_canonicalize_label` (`:720-732`) uses `any(kw in s ...)`. Executed probe:

```text
'attack10'  -> 0 (Benign)     # "0" keyword, checked before other keywords
'abnormal'   -> 0 (Benign)     # contains "normal"
'unknown-xyz'-> 1 (DoS)        # fallback, see problem 2
'10'         -> 1 (DoS)        # digit string, out of 0..3 range -> fallback
```

### 2. Unknown attack -> DoS; every "web attack" -> BruteForce — CONFIRMED

The final fallback in `_canonicalize_label` returns `1` (DoS) for any
unrecognised string, and out-of-range integers/digit strings also return `1`.
Probe: `Heartbleed`, `Bot`, `Infiltration`, `Mirage Tunnel`, `4`, `99` all
become `DoS`. `Web Attack - XSS` and `Web Attack - Sql Injection` become
`BruteForce` because of the `"web attack"` keyword in the BruteForce tuple.
The four classes also miss attack families the data actually supports
(CIC-IDS2017 alone has 15 attack categories besides Benign, e.g. Web Attack,
Bot, Infiltration, DDoS variants).

### 3. Number of classes fixed at 4 — CONFIRMED (at dataset level)

`TRAFFIC_CLASSES` is a single global at `dataset_loader.py:26`; the synthetic
generator hard-codes priors `[0.44, 0.22, 0.18, 0.16]` (`:442-444`);
`load_csv_flows` always sets `present_classes = TRAFFIC_CLASSES` (`:847`)
even when a CSV contains fewer/more classes; out-of-range numeric labels are
judged against `len(TRAFFIC_CLASSES)`. Only the model layer is parameterised
(`RobustIDSNet(..., num_classes=...)`), so there is no dataset configuration
from which the class set is derived.

### 4. Checkpoint saves no schema/scaler/encodings/class names; no loader — CONFIRMED

Two `torch.save` sites exist and neither saves a usable bundle:

- `models/ids_classifier.py:354-365`: `model_state_dict`, `input_dim`,
  `hidden_dims`, `num_classes`, `dropout`, `best_epoch`, `best_val_loss`.
- `defenses/hardening.py:236-248`: same plus `train_eps`,
  `best_composite_score`.

No schema, scaler, categorical encodings, class names, feature squeezer
reference bank, Mahalanobis detector parameters, or detector threshold are
saved. There is **no** `torch.load` anywhere in the repository and no
`weights_only` handling. Checkpoints are also excluded from git by `.gitignore`
(`*.pt`), so they are not versioned.

### 5. Random CSV split, no deduplication, possible leakage — CONFIRMED

Both `generate_synthetic_flows` (`:574-585`) and `load_csv_flows` (`:810-818`)
use stratified `train_test_split` with a random shuffle. There is no
deduplication anywhere (`grep -i duplicat` finds nothing) and no
time/day/scenario split support: `load_csv_flows` **drops** the `timestamp`
column (`:759`) before splitting, so a time split is impossible on the current
code path. Minor additional leakage: categorical `pd.factorize` is computed on
the full frame before the split (category set leaks), although imputation
medians and `raw_min`/`raw_max` are correctly computed from the train split.

### 6. Port memorisation not tested — CONFIRMED

The only port-derived feature is `dst_port_tier` (synthetic, `:66-72`) and,
for CSVs, any column containing `"port"` is forced immutable via
`_IMMUTABLE_KEYWORDS` (`:699-709`). There is no with/without-port ablation,
no experiment that drops or permutes port features, and no test of whether
performance survives port removal. A model that memorises service ports
instead of behaviour would pass the current suite.

### 7. "Full Stack" counts rejection as success — CONFIRMED

`benchmarks/robustness_curves.py:755-756`: for `eps > 0`,
`eff_pgd = mean((raw_predictions == y_true) | is_rejected)` — rejection is
counted as a defence success. For `eps == 0` (`:746-747`) rejection counts as
an error, so the same column mixes two different definitions. Selective
accuracy on accepted samples and rejection rates **are** computed
(`:737-740`, `:872`) and stored in the JSON, but the headline
`pgd_accuracies` for the Full Stack is the defence rate, not accuracy. The
README's interpretation section discloses this inconsistency, but the
headline table still presents it next to ordinary accuracies.

### 8. No adaptive attacks — CONFIRMED

Only FGSM and PGD against the raw classifier are implemented
(`robustness/gradient_eval.py`). `pgd_attack` accepts `restarts` (default 1,
`:180`) but no caller passes `restarts > 1`. Feature squeezing is evaluated on
attacks generated against the *unsqueezed* model, and the Mahalanobis
detector on attacks generated against the PGD-AT model — neither attack
knows about the defence it is supposed to defeat. There is no BPDA and no
detector-aware attack.

### 9. Perturbations need not be realisable flows — CONFIRMED

Constraints are only per-coordinate: `L_inf` ball, `[x_min, x_max]` bounds, and
the immutable mask `M` (`project_domain_perturbation`). No cross-feature
relations are enforced or checked — e.g. packet/byte rate vs. packet count
and duration, mean IAT vs. duration, `active + idle` vs. duration, or
packet-length vs. byte totals. The synthetic generator couples features via
latent factors, but the attack perturbs each mutable coordinate independently
within the box. Results are therefore valid only for the feature-space threat
model, not for realisable packets.

### 10. LICENSE and CI missing — CONFIRMED

No `LICENSE` file exists; `pyproject.toml` declares `license = "MIT"` and
the README badges/links claim MIT, but there is no licence text to agree with.
There is no `.github/` directory and no CI workflow. (Separately, there is
also no `docker-compose.yml` or `.env.example` yet — expected at this stage.)

## 5. Additional findings (not in the original list)

- **A1. Committed results are internally consistent but not bit-for-bit
  reproducible.** Every number in the README summary tables matches
  `results/benchmark_metrics.json` (e.g. baseline 0.9804 clean / 0.2254 PGD
  @0.10; Full Stack 0.9125 / 0.7650; OOD AUROC 0.8785), and a full rerun with
  the same `config` and seed reproduces the same qualitative ordering in
  53 s — but adversarial metrics differ by up to 2.0 pp (§2). The JSON
  records hyperparameters and seed but **no git commit, Python/PyTorch
  versions, or command line**, so the exact original run cannot be replayed
  or audited as committed.
- **A2. Evaluation is thin.** `evaluate_classifier` reports only accuracy and
  macro F1. There is no per-class precision/recall/F1, PR-AUC, or confusion
  matrix anywhere — all required by the acceptance criteria.
- **A3. No production code exists yet.** No sensor, inference service,
  Suricata/NFStream/Zeek integration, database, alerting, or dashboard.
  The repository is a research lab only, as expected at Phase 0.
- **A4. No secrets in code** (grep for password/key/secret finds nothing) —
  a good baseline to preserve.
- **A5. Tests encode current behaviour.** `test_synthetic_dataset_schema_and_bounds`
  asserts exactly 4 classes and 20 features; the CSV test checks only the
  labels the current keyword map happens to handle. Phase 1 fixes need new
  tests, and some existing assertions will need updating deliberately.

## 6. Plan (phases, gates, and what each must produce)

| Phase | Scope | Exit gate (no gate, no next phase) |
|---|---|---|
| 0 (this) | Run/verify, plan, short design | Owner approves plan + decisions in §7 |
| 1 | Fix the 10 problems; build a versioned, checksummed model bundle with safe loader; add a regression test per fix | `pytest` green on a machine with PyTorch; bundle round-trip test passes |
| 2 | Real-data pipeline: PCAP -> one extractor -> features. NFStream vs Zeek spike on the same PCAP; corrected CIC-IDS2017 labelling; same-PCAP/same-features test | Feature-parity test green; extractor decision recorded with measured evidence |
| 3 | Train and evaluate NN vs Random Forest / LightGBM; per-class report + confusion matrix; time-based split; with/without-port ablation | Better model chosen on numbers, weak results stated plainly |
| 4 | Service, PostgreSQL/SQLite, alerting, dashboard; PCAP-replay tests | Replay test reproduces training features; dashboard behind login, not public |
| 5 | Isolated-environment attack tests; BPDA vs squeezing; detector-aware Mahalanobis attack; multiple restarts | Adaptive results reported separately from non-adaptive |
| 6 | Silent mode on the real server for two weeks; threshold tuning against Suricata alerts | False-alarm/day and missed-attack trade-off measured |
| 7 | Enable alerts; operations/troubleshooting guide; Arabic 5-lesson workshop | Guide + workshop delivered |

Hard rules are treated as constraints on every phase: monitor/alert only,
never attack the real server, store statistical features only (no payloads),
no external transmission except the named alert channel with minimum detail,
no secrets in code, no fabricated numbers (every reported number carries the
command that produced it), and no large download or server change without
prior approval.

## 7. Short design (provisional, to be confirmed by decisions below)

```text
Sensor (passive, least privilege, PCAP replay supported)
  -> Flow extractor (ONE tool + ONE feature definition set, shared by
     training and production)
  -> Validation + preprocessing (schema-checked; reject on mismatch)
  -> Model bundle (classifier + anomaly detector + threshold + scaler +
     encodings + class names, versioned, checksummed, weights_only load)
  -> Storage (PostgreSQL if volume warrants, else SQLite; retention-based
     automatic deletion)
  -> Alerts (severity, deduplication, rate limiting) + Dashboard (login,
     alerts with reasons, health, correct / false-alarm labelling that
     NEVER triggers automatic retraining)
Suricata runs alongside as a rule-based reference; agreement/disagreement
is measured, not assumed.
Retraining is manual and owner-approved, with rollback to the previous bundle.
```

- **Extractor (provisional).** The leading candidate is **NFStream**: it
  accepts both a PCAP file and a live interface, computes post-mortem flow
  statistics (packet-size / inter-arrival mean, std, min, max, flag counts)
  in one Python code path, is extensible via NFPlugins, and uses nDPI for
  application labelling. That fits the hard requirement that training and
  production compute features identically. Zeek produces richer protocol
  logs, but its feature set differs from NFStream's, so using Zeek for the
  model would risk a train/prod feature mismatch. Provisional role for Zeek
  (if used at all): reference / labelling aid only, never the model input.
  This is **not** a final decision: Phase 2 must benchmark both on the same
  PCAPs (throughput, dropped flows, latency, feature parity) and record the
  decision with evidence.
- **Dataset (provisional).** CIC-IDS2017 (UNB) is a candidate because PCAPs
  are available, but it has documented labelling and feature-generation
  errors. Liu et al. (IEEE CNS 2022) published a corrected dataset with
  fixed CICFlowMeter labelling logic; a further fixed version exists from
  Lanvin et al. Phase 2 must verify which correction to use, whether it
  applies to the PCAPs (not only the CSVs), and what licence/terms apply,
  and must download nothing before approval (published mirror sizes differ
  widely — about 8 GB in one lab guide vs. 53 GB in a Hugging Face mirror —
  so no size is asserted here).
- **Storage.** Default to **SQLite** (small server, flow statistics only),
  with a PostgreSQL migration path if measured volume or query load
  requires it. Retention is enforced by automatic deletion after
  **7 days** (owner-confirmed). Alerts go to **Telegram** only, with
  minimum detail.
- **Safety defaults.** Monitor/alert only — no blocking, no firewall changes.
  Sensor runs with the minimum privilege needed for passive capture
  (e.g. `CAP_NET_RAW`/`CAP_NET_ADMIN` only if capture requires it, via a
  dedicated user, never root for the inference service). All services run in
  Docker Compose with `restart` policies and CPU/memory limits so the IDS
  cannot starve the host's own services.
- **What remains theoretical (to be stated in every report).** Feature-space
  `L_inf` attacks are not packet-realisation attacks until Phase 1 adds
  cross-feature relation checks; synthetic results are educational only.

## 8. Decisions requested before Phase 1

1. **D1 — PyTorch for test verification.** Approve installing PyTorch in the
   sandbox venv from PyPI (906 MB wheel + CUDA dependencies, several GB),
   or run the suite on the owner's machine with a CPU-only install instead?
2. **D2 — Server facts.** Interface, CPU/RAM/disk, services, and expected
   traffic (Mbps/flows per second) of the server to monitor.
3. **D3 — Permission.** Written permission to monitor this server: yes/no.
4. **D4 — Alert channel.** Email, Telegram, or Slack (one primary).
5. **D5 — Retention.** Confirm 30 days for stored flow features and alerts.
6. **D6 — Licence.** Confirm MIT (matching `pyproject.toml`) before a
   `LICENSE` file is added.
7. **D7 — Dataset/extractor approval gate.** Confirm that Phase 2 may
   research (not download) the corrected CIC-IDS2017 and the NFStream/Zeek
   spike before any download is proposed.
