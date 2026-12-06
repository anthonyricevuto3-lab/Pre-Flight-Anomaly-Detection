"""Default configuration for the synthetic fault-detection benchmark.

Every generated result is simulation-based. The four channels match the
Azure API demo: rpm, temperature, pressure, voltage.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

DEFAULT_BENCHMARK_SEED: int = 42

CHANNELS: Tuple[str, ...] = ("rpm", "temperature", "pressure", "voltage")

CHANNEL_UNITS: Dict[str, str] = {
    "rpm": "revolutions per minute",
    "temperature": "degrees Celsius",
    "pressure": "PSI",
    "voltage": "volts",
}

# Meaningful-change thresholds used by causal features (sensor units).
# A sample-to-sample absolute delta at or above these values counts as a
# "meaningful change" for the time-since-change feature.
MEANINGFUL_CHANGE: Dict[str, float] = {
    "rpm": 15.0,
    "temperature": 0.4,
    "pressure": 20.0,
    "voltage": 0.05,
}

# Quantization grid for the fresh freeze study, matching the demo CSV
# resolution (integer RPM, one decimal place on the other channels).
# The original seed-42 benchmark leaves this unused.
SENSOR_RESOLUTION: Dict[str, float] = {
    "rpm": 1.0,
    "temperature": 0.1,
    "pressure": 0.1,
    "voltage": 0.1,
}


@dataclass(frozen=True)
class BenchmarkConfig:
    """Documented default benchmark settings."""

    seed: int = DEFAULT_BENCHMARK_SEED
    sampling_interval_s: float = 1.0
    run_length: int = 360
    n_source_runs: int = 36
    train_fraction: float = 0.50
    val_fraction: float = 0.25
    test_fraction: float = 0.25
    # False-alert budget used when selecting thresholds on validation.
    # Units: alert episodes per clean operating hour.
    false_alert_budget_per_clean_hour: float = 2.0
    # Temporal feature windows (samples). Warm-up: first ``window-1`` scores
    # still emit, but trailing statistics use only available past samples.
    trailing_window: int = 10
    slope_window: int = 5
    # Isolation Forest hyperparameters (shared by raw and temporal variants).
    iforest_estimators: int = 100
    iforest_contamination: float = 0.05
    iforest_random_state: int = DEFAULT_BENCHMARK_SEED
    channels: Tuple[str, ...] = CHANNELS
    channel_units: Dict[str, str] = field(default_factory=lambda: dict(CHANNEL_UNITS))
    meaningful_change: Dict[str, float] = field(
        default_factory=lambda: dict(MEANINGFUL_CHANGE)
    )
    # Default prefix keeps published seed-42 run ids (``src_000`` ...).
    run_id_prefix: str = "src"
    # When True, every channel is rounded to ``SENSOR_RESOLUTION`` so healthy
    # steady samples and injected freezes share one sensor grid.
    quantize_to_resolution: bool = False

    def to_dict(self) -> Dict[str, object]:
        """Serialize configuration for machine-readable results."""
        return asdict(self)


DEFAULT_CONFIG = BenchmarkConfig()

REPO_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = REPO_ROOT / "artifacts" / "benchmark"

# Sensor relationship assumptions (documented for reviewers):
SENSOR_ASSUMPTIONS: List[str] = [
    "RPM is the primary commanded load proxy; idle ~900, cruise ~1600.",
    "Temperature rises with RPM (thermal load) plus slow ambient wander.",
    "Pressure increases with RPM (simplified oil/hydraulic pressure proxy).",
    "Voltage stays near 28 V with small load-related dips as RPM rises.",
    "Normal operation includes steady phases and smooth transitions "
    "(spool-up / spool-down) so false alarms during legitimate change are "
    "measurable.",
    "This is a simulation for method comparison, not certified aircraft data.",
]
