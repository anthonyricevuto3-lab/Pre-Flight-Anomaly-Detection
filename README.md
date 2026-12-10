# Pre-Flight Anomaly Detection

The Azure API flags unusual aircraft sensor readings using the median and median absolute deviation (MAD). A separate offline benchmark tests how quickly detectors catch injected faults and how often they alert during clean operation.

On fresh synthetic test runs, adding a persistence rule caught **200 of 200 sensor freezes** that MAD alone missed. Median detection delay was **19.5 seconds**, with **4 additional false-alert episodes in 10 clean hours**. [See the freeze benchmark and its evaluation protocol](#persistence-rule-for-in-range-freezes-fresh-runs).

## Problem

Pre-flight and ground-run sensor streams (RPM, temperature, pressure,
voltage) need alerts for spikes, gradual bias drift, and silent sensor
freezes—including freezes that stay inside the normal band. Pointwise
detectors miss in-range freezes; temporal features can help but may false-alarm
during legitimate transitions. This repo keeps a simple MAD service for
unordered API readings and studies richer detectors offline.

## Datasets

| Dataset | Role | Labels | Notes |
|---------|------|--------|-------|
| `airplane_data.csv` | Azure API demo / training file for the deployed MAD model | **Unlabeled** | **62** numeric rows. **Origin unknown** (no provenance in-repo). GET `/api/detect_anomalies` analyzes these rows; the anomaly **percentage is a descriptive statistic**, not a labeled score. |
| Synthetic benchmark (`benchmark/`) | Train / val / test fault-detection study | Labeled spike, bias drift, sensor freeze + clean runs | Seeded generator; every artifact is marked **SIMULATION-BASED**. |

Default benchmark seed: **42**. Independent source runs: **36** (train/val/test ≈ 50%/25%/25% by **source run** before fault variants). Fit on **nominal train runs only**. Thresholds chosen on **validation** against **≤ 2.0 false-alert episodes per clean operating hour**, then frozen for test.

## Measured comparison (held-out test, seed 42)

Regenerated from `artifacts/benchmark/results.json` after
`python -m benchmark.run`.

| Detector | Detected events | Recall | FA / clean hour | Clean hours | Missed | Median TTD (s) |
|----------|-----------------|--------|-----------------|-------------|--------|----------------|
| `mad` | 13/36 | 0.361 | 1.111 | 0.9000 | 23 | 0.0 |
| `iforest_raw` | 13/36 | 0.361 | 13.333 | 0.9000 | 23 | 2.0 |
| `iforest_temporal` | 0/36 | 0.000 | 0.000 | 0.9000 | 36 | n/a |

Recall by fault type (test):

- `mad`: bias_drift=0.222, sensor_freeze=0.333, spike=0.556
- `iforest_raw`: bias_drift=0.222, sensor_freeze=0.389, spike=0.444
- `iforest_temporal`: bias_drift=0.000, sensor_freeze=0.000, spike=0.000

**Interpretation (simulation only):** MAD matched raw Isolation Forest on
overall test recall and stayed near the false-alert budget; raw IF’s test
false-alert rate rose well above the validation budget. Temporal IF met the
budget only with a threshold that detected **no** test events—rolling
features did not help under this protocol. MAD still missed **12**
`sensor_freeze` events (pointwise MAD cannot see an in-range frozen
channel).

### Replay plot (documented selection rule)

Test-partition in-range `sensor_freeze`, lexicographically smallest
`run_id`. Shows the frozen channel, injected interval, and each detector’s
first alert or miss:

![SIMULATION replay of an in-range frozen sensor](artifacts/benchmark/replay_freeze.png)

Machine-readable results: [`artifacts/benchmark/results.json`](artifacts/benchmark/results.json).

Seed 42 is development evidence for the freeze rule below. It is not reused as that rule's test set. MAD missed 12 freeze events there (freeze recall 0.333, so not every freeze). Temporal Isolation Forest missed all 36 test events.

## Persistence rule for in-range freezes (fresh runs)

Question: can a causal persistence rule catch a sensor that freezes inside its normal range without repeatedly flagging healthy, steady sensors?

The rule watches each channel separately. A candidate starts at the first sample, after a gap longer than 1.5 s, or when the value leaves the anchor tolerance. It alerts only after the value has stayed within tolerance of that **anchor** for the minimum duration, so a slow ramp does not count just because each step is small. State resets between runs. Labels are not inputs. The Azure API is unchanged.

This study uses a **new** corpus, seed `20261205`, run ids `fresh_*` (disjoint from `src_*`). 400 source runs are split 200/100/100 **before** faults. Samples are quantized to the demo CSV resolution (1 rpm, 0.1 °C, 0.1 PSI, 0.1 V), including healthy steady periods. Validation chooses tolerances and durations from a fixed grid under the same **2.0 false alerts per clean hour** budget. The choice froze before the test scores below were computed.

Selected freeze setting (validation, also used inside the combined detector): **exact code** (tolerance 0 on every channel) for **20 s**. The combined detector keeps the MAD threshold chosen for the MAD baseline (`2.9476`).

| Detector | Spike | Drift | Freeze | FA episodes | Clean h | FA/h | Steady FA | Steady h | Freeze delay (s) | Freezes missed |
|----------|-------|-------|--------|-------------|---------|------|-----------|----------|------------------|----------------|
| `mad` | 41/100 | 24/100 | 0/200 | 0 | 10.0000 | 0.000 | 0 | 8.0067 | n/a | 200 |
| `freeze` | 1/100 | 2/100 | 200/200 | 4 | 10.0000 | 0.400 | 3 | 8.0067 | 19.5 | 0 |
| `combined` | 42/100 | 26/100 | 200/200 | 4 | 10.0000 | 0.400 | 3 | 8.0067 | 19.5 | 0 |

The Freeze column is event overlap: an event counts when any system alert overlaps it. On this test partition that is 0/200 for MAD and 200/200 for the freeze rule and the combined detector. A second count uses only a new persistence alert on the injected channel. The alert must start at or after labeled onset and at or before event end. An alert already active at onset counts only when its start is exactly the onset. That same-channel count is also 200/200 for both the freeze rule and the combined detector. The delays from labeled onset, recomputed from the episode data, are 2 at 16 s, 3 at 17 s, 11 at 18 s, 84 at 19 s, and 100 at 20 s. Alongside that recall, the freeze rule and the combined detector each raise 4 false-alert episodes over 10.0000 clean hours (0.400 per hour). Three of those four episodes sit entirely inside idle or cruise (8.0067 steady hours).

The 20 s timer starts when the quantized value first becomes constant. Detection delay is measured from labeled fault onset, so a last-value freeze can alert in under 20 s after the label while the hold from the first constant sample is still 20 s. On `fresh_005_freeze_temperature` the temperature code is first constant at 192 s, the label starts at 193 s, and the same-channel alert starts at 212 s: 20 s from the first constant sample and 19 s from onset. These counts are outputs of this seeded run, not constants in the detector.

Combined minus MAD on these runs: **200** additional freezes (event-overlap median delay **19.5 s**), plus 1 spike and 2 drift overlaps, at **+4** false-alert episodes (0.000 → 0.400 per hour) over 10.0000 clean hours.

Injected freezes are noiseless holds of one quantized code, which is easier than a real stuck sensor, especially on RPM and pressure where healthy noise is many bins wide. Voltage noise (~0.04 V) is smaller than the 0.1 V bin, so a healthy voltage trace can sit on one code; the 3 steady false alerts are that cost. These are synthetic scores, not operational aircraft performance.

Replay rule: smallest in-range test freeze id, and the smallest clean test id's earliest longest cruise, on one shared time and sensor scale (`fresh_005_freeze_inrange_temperature` vs `fresh_005_clean`).

![SIMULATION: in-range freeze versus healthy steady](artifacts/benchmark_freeze/replay_freeze_vs_steady.png)

```powershell
python -m benchmark.freeze_study
```

Artifacts: [`artifacts/benchmark_freeze/results.json`](artifacts/benchmark_freeze/results.json). The original seed-42 files under `artifacts/benchmark/` are not overwritten.

## Reproduce the benchmark

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-benchmark.txt
python -m benchmark.run
python -m benchmark.measure_latency
```

**Linux / macOS**

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-benchmark.txt
python -m benchmark.run
python -m benchmark.measure_latency
```

Smoke (CI / quick check):

```powershell
python -m benchmark.run --smoke --seed 42
```

Benchmark dependencies (`scikit-learn`, `matplotlib`) stay in
`requirements-benchmark.txt` and are **not** required by the Azure runtime.

---

## Azure API (MAD, unordered readings)

The deployed default remains the median/MAD detector over the four channels.
It is compatible with **standalone, unordered** readings. Temporal /
Isolation Forest models stay **offline** unless ordered timestamps and run
boundaries are explicitly supported by the API.

### Warm inference path

- Ordinary warm `POST` requests reuse a versioned in-process MAD artifact
  (`mad-v1`) via `preflight.model_cache`.
- The cache refreshes when `TRAINING_DATA_PATH` or the file mtime/size
  fingerprint changes. Fit completes on a temporary instance; the swap is
  locked so callers never see a half-initialized model.
- If loading fails, `TrainingDataError` is raised and any previously good
  cache is left intact.
- Routes, response fields, single/batch JSON shapes, and the **10,000**
  reading request cap are preserved. Non-finite POST values are rejected
  (same rule as the CSV loader). GET training-data analysis is labeled as
  an unlabeled demo summary.

### Local latency (not Azure production)

From `python -m benchmark.measure_latency` on this machine (62-row CSV,
30 warm repeats). First-request cost is separate from warm median.
`MAX_READINGS_PER_REQUEST=10000` is a **cap**, not a throughput claim.

| Batch | Legacy warm median (s) | Cached warm median (s) |
|-------|------------------------|-------------------------|
| 1 | ~0.00026 | ~0.00020 |
| 64 | ~0.00034 | ~0.00029 |
| 512 | ~0.00101 | ~0.00098 |

Full JSON: [`artifacts/benchmark/latency_local.json`](artifacts/benchmark/latency_local.json).

## Documentation (engineering assurance)

| Document | Purpose |
|----------|---------|
| [`docs/SOFTWARE_REQUIREMENTS.md`](docs/SOFTWARE_REQUIREMENTS.md) | Uniquely identified, traceable requirements (NPR 7150.2D). |
| [`docs/CODING_STANDARDS.md`](docs/CODING_STANDARDS.md) | Power of Ten rules adapted to Python + project conventions. |
| [`docs/SOFTWARE_ASSURANCE.md`](docs/SOFTWARE_ASSURANCE.md) | V&V approach, architecture record, secure-coding controls. |
| [`docs/NASA_COMPLIANCE_MATRIX.md`](docs/NASA_COMPLIANCE_MATRIX.md) | Item-by-item disposition against referenced NASA guidance. |

## Architecture

```
function_app.py            # Thin HTTP entry point (Azure Functions)
preflight/                 # Application package
  config.py                #   constants & configuration
  errors.py                #   typed exception hierarchy
  robust_stats.py          #   median / MAD primitives
  anomaly_model.py         #   RobustAnomalyDetector (+ continuous score)
  model_cache.py           #   versioned warm MAD cache
  data_repository.py       #   CSV loading & seeded augmentation
  service.py               #   orchestration & report construction
  api_support.py           #   CORS, JSON, sanitized error responses
benchmark/                 # Offline SIMULATION benchmark (optional deps)
artifacts/benchmark/       # results.json, comparison table, replay plot
tests/                     # Verification suite (pytest)
docs/                      # NASA-aligned engineering documentation
airplane_data.csv          # Unlabeled API demo dataset (origin unknown)
```

## Quick Start (API local)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
func start                      # Azure Functions Core Tools required
```

## Verification

```powershell
pip install -r requirements-benchmark.txt
flake8 preflight function_app.py tests benchmark
mypy preflight function_app.py
pytest
python -m benchmark.run --smoke --seed 42
```

## API

### `GET /api/detect_anomalies`
Analyzes the unlabeled demo CSV and returns normal operating ranges,
a per-feature summary, and flagged rows. The anomaly percentage is
**descriptive** for that file only.

### `POST /api/detect_anomalies`
Classifies one or more caller-supplied readings against the cached MAD model.

```json
{
  "rpm": 1500,
  "temperature": 75.0,
  "pressure": 3000,
  "voltage": 28.0
}
```

A single object or an array of objects is accepted. Up to
`MAX_READINGS_PER_REQUEST` (10,000) readings per request are processed.

### `GET /api/health`
Returns service name, version, and a UTC timestamp.

## Configuration

| Environment variable | Default | Purpose |
|----------------------|---------|---------|
| `TRAINING_DATA_PATH` | `<repo>/airplane_data.csv` | Override training data location (cache refreshes on path/fingerprint change). |
| `ALLOWED_ORIGINS` | `*` | CORS allowed origin. Set to an explicit origin in production. |

## Security Notes

- The previous `/debug` endpoint has been **removed** per NASA Secure Coding guidance.
- Error responses are sanitized; internal detail is logged server-side only.
- For production, set `ALLOWED_ORIGINS` and require authentication.

## Demo Frontend

A demo frontend is included at [`frontend/index.html`](frontend/index.html).
Set `FUNCTION_URL` in `frontend/script.js` to point at your function host.

## Repository

https://github.com/anthonyricevuto3-lab/Pre-Flight-Anomaly-Detection
