"""Local cold vs warm MAD inference timing (not a throughput benchmark).

Measures the previous per-request fit path against the cached warm path
under the same batch sizes and repetition counts. The configured 10,000
reading request cap is a DoS guard, not a throughput measurement.

Usage (from repository root):

  PowerShell:
    .\\.venv\\Scripts\\python.exe -m benchmark.measure_latency

  Linux / macOS:
    .venv/bin/python -m benchmark.measure_latency
"""

from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path
from typing import Dict, List

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from preflight import model_cache, service  # noqa: E402
from preflight.anomaly_model import RobustAnomalyDetector  # noqa: E402
from preflight.config import (  # noqa: E402
    MAX_READINGS_PER_REQUEST,
    REQUIRED_FEATURES,
    training_data_path,
)
from preflight.data_repository import load_training_samples  # noqa: E402


def _legacy_detect(readings: List[dict], csv_path: Path) -> dict:
    """Previous POST path: load CSV and fit on every request."""
    samples = load_training_samples(csv_path)
    detector = RobustAnomalyDetector(REQUIRED_FEATURES).fit(samples)
    processed = []
    anomalous = []
    for reading in readings:
        row = [float(reading[name]) for name in REQUIRED_FEATURES]
        processed.append(reading)
        from preflight.anomaly_model import OUTLIER_LABEL

        if detector.classify_row(row) == OUTLIER_LABEL:
            anomalous.append(reading)
    return {
        "total_readings_analyzed": len(processed),
        "anomalous_data": anomalous,
    }


def _time_calls(fn, repeats: int) -> List[float]:
    timings: List[float] = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        timings.append(time.perf_counter() - start)
    return timings


def main() -> int:
    csv_path = training_data_path()
    reading = {"rpm": 1500.0, "temperature": 75.0, "pressure": 3000.0, "voltage": 28.0}
    batches = {
        "single_reading": [reading],
        "batch_64": [dict(reading) for _ in range(64)],
        "batch_512": [dict(reading) for _ in range(512)],
    }
    warm_repeats = 30
    # Cap is documented separately; we do not time 10k as throughput.
    assert MAX_READINGS_PER_REQUEST == 10_000

    results: Dict[str, object] = {
        "label": "LOCAL timing only — not Azure production latency",
        "training_data": str(csv_path),
        "warm_repeats": warm_repeats,
        "note": (
            "First-request (cold) cost is reported separately from warm median. "
            "MAX_READINGS_PER_REQUEST=10000 is a request cap, not a throughput metric."
        ),
        "batches": {},
    }

    for name, batch in batches.items():
        model_cache.clear_cache()

        cold_legacy = _time_calls(lambda: _legacy_detect(batch, csv_path), 1)[0]
        warm_legacy = _time_calls(lambda: _legacy_detect(batch, csv_path), warm_repeats)

        model_cache.clear_cache()
        cold_cached = _time_calls(lambda: service.detect_readings(batch, csv_path), 1)[0]
        # Cache is warm after the cold call.
        warm_cached = _time_calls(lambda: service.detect_readings(batch, csv_path), warm_repeats)

        results["batches"][name] = {
            "batch_size": len(batch),
            "legacy_per_request_fit": {
                "cold_s": cold_legacy,
                "warm_median_s": statistics.median(warm_legacy),
                "warm_mean_s": statistics.mean(warm_legacy),
            },
            "cached_model": {
                "cold_first_request_s": cold_cached,
                "warm_median_s": statistics.median(warm_cached),
                "warm_mean_s": statistics.mean(warm_cached),
            },
        }

    out = _REPO_ROOT / "artifacts" / "benchmark" / "latency_local.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
