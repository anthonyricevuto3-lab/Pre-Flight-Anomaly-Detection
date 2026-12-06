"""Seeded generator for independent synthetic aircraft-sensor runs.

Partition assignment happens on source runs before fault variants or
windowing. Every derivative of a source run stays in the same partition.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from .config import (
    CHANNELS,
    SENSOR_RESOLUTION,
    BenchmarkConfig,
    DEFAULT_CONFIG,
    SENSOR_ASSUMPTIONS,
)

Phase = str
FaultType = str  # "none" | "spike" | "bias_drift" | "sensor_freeze"


@dataclass
class FaultEvent:
    """Labeled injected fault metadata."""

    fault_type: FaultType
    channel: str
    start_idx: int
    end_idx: int
    severity: float
    description: str


@dataclass
class SensorRun:
    """One independent, timestamped sensor run (simulation)."""

    run_id: str
    source_run_id: str
    partition: str
    sampling_interval_s: float
    timestamps_s: List[float]
    phases: List[Phase]
    samples: List[List[float]]  # rows in CHANNELS order
    fault: Optional[FaultEvent]
    is_clean: bool
    notes: List[str] = field(default_factory=list)

    @property
    def n_samples(self) -> int:
        return len(self.samples)

    @property
    def duration_hours(self) -> float:
        if self.n_samples < 2:
            return 0.0
        return (self.timestamps_s[-1] - self.timestamps_s[0] + self.sampling_interval_s) / 3600.0


@dataclass
class BenchmarkDataset:
    """Full synthetic benchmark corpus with documented provenance."""

    seed: int
    config: BenchmarkConfig
    runs: List[SensorRun]
    assumptions: List[str]
    simulation_label: str = "SIMULATION-BASED"

    def runs_in(self, partition: str) -> List[SensorRun]:
        return [run for run in self.runs if run.partition == partition]

    def clean_runs_in(self, partition: str) -> List[SensorRun]:
        return [run for run in self.runs_in(partition) if run.is_clean]

    def fault_runs_in(self, partition: str) -> List[SensorRun]:
        return [run for run in self.runs_in(partition) if not run.is_clean]

    def summary(self) -> Dict[str, object]:
        by_part: Dict[str, Dict[str, int]] = {}
        for part in ("train", "val", "test"):
            part_runs = self.runs_in(part)
            by_part[part] = {
                "total_runs": len(part_runs),
                "clean_runs": sum(1 for r in part_runs if r.is_clean),
                "fault_runs": sum(1 for r in part_runs if not r.is_clean),
                "source_runs": len({r.source_run_id for r in part_runs}),
            }
        return {
            "simulation_label": self.simulation_label,
            "seed": self.seed,
            "n_independent_source_runs": self.config.n_source_runs,
            "n_total_runs_including_fault_variants": len(self.runs),
            "partitions": by_part,
            "channels": list(self.config.channels),
            "assumptions": list(self.assumptions),
        }


def generate_dataset(config: BenchmarkConfig = DEFAULT_CONFIG) -> BenchmarkDataset:
    """Build the full benchmark corpus under a fixed seed.

    Steps:
    1. Create independent nominal source runs.
    2. Assign each source run to train/val/test.
    3. Keep the clean source run and inject labeled fault variants,
       preserving the source partition.
    """
    rng = random.Random(config.seed)
    source_runs = [
        _generate_nominal_run(f"{config.run_id_prefix}_{index:03d}", config, rng)
        for index in range(config.n_source_runs)
    ]
    partitions = _assign_partitions(len(source_runs), config, rng)

    all_runs: List[SensorRun] = []
    for source, partition in zip(source_runs, partitions):
        clean = _clone_run(source, run_id=f"{source.run_id}_clean", partition=partition)
        all_runs.append(clean)

        # Training keeps only clean runs for fitting; still emit a few
        # labeled fault variants in train for completeness of the corpus,
        # but fitting code must use clean_runs_in("train") only.
        variants = _inject_fault_variants(source, partition, config, rng)
        all_runs.extend(variants)

    return BenchmarkDataset(
        seed=config.seed,
        config=config,
        runs=all_runs,
        assumptions=list(SENSOR_ASSUMPTIONS),
    )


def _assign_partitions(
    n_runs: int,
    config: BenchmarkConfig,
    rng: random.Random,
) -> List[str]:
    """Assign whole source runs to partitions before any fault injection."""
    indices = list(range(n_runs))
    rng.shuffle(indices)
    n_train = int(round(n_runs * config.train_fraction))
    n_val = int(round(n_runs * config.val_fraction))
    # Remainder goes to test so sizes sum to n_runs.
    n_test = n_runs - n_train - n_val
    assert n_train + n_val + n_test == n_runs
    assert n_train > 0 and n_val > 0 and n_test > 0

    labels = ["train"] * n_train + ["val"] * n_val + ["test"] * n_test
    assignment = [""] * n_runs
    for index, label in zip(indices, labels):
        assignment[index] = label
    return assignment


def _generate_nominal_run(
    run_id: str,
    config: BenchmarkConfig,
    rng: random.Random,
) -> SensorRun:
    """Generate one clean run with idle / spool / cruise / spool-down phases."""
    n = config.run_length
    dt = config.sampling_interval_s
    # Phase schedule (samples): idle, spool-up, cruise, spool-down, idle.
    boundaries = _phase_boundaries(n, rng)
    rpm_profile = _rpm_profile(n, boundaries, rng)
    samples: List[List[float]] = []
    phases: List[Phase] = []
    timestamps = [i * dt for i in range(n)]

    # Slow ambient wander shared across the run.
    ambient = rng.uniform(-1.5, 1.5)
    for i in range(n):
        phase = _phase_at(i, boundaries)
        rpm = rpm_profile[i] + rng.gauss(0.0, 8.0)
        # Sensor relationship assumptions (see SENSOR_ASSUMPTIONS).
        temperature = 55.0 + 0.018 * rpm + ambient + rng.gauss(0.0, 0.35)
        pressure = 1800.0 + 0.85 * rpm + rng.gauss(0.0, 18.0)
        voltage = 28.2 - 0.0004 * rpm + rng.gauss(0.0, 0.04)
        row = [rpm, temperature, pressure, voltage]
        if config.quantize_to_resolution:
            row = [
                quantize_value(value, SENSOR_RESOLUTION[name])
                for name, value in zip(CHANNELS, row)
            ]
        samples.append(row)
        phases.append(phase)

    # Guarantee at least one legitimately steady cruise segment exists.
    notes = [
        "Includes steady cruise and smooth transitions.",
        "SIMULATION-BASED nominal run.",
    ]
    if config.quantize_to_resolution:
        notes.append("Quantized to the documented sensor resolution.")
    return SensorRun(
        run_id=run_id,
        source_run_id=run_id,
        partition="",  # filled after assignment for derivatives
        sampling_interval_s=dt,
        timestamps_s=timestamps,
        phases=phases,
        samples=samples,
        fault=None,
        is_clean=True,
        notes=notes,
    )


def _phase_boundaries(n: int, rng: random.Random) -> Tuple[int, int, int, int]:
    """Return (spool_start, cruise_start, spool_down_start, final_idle_start)."""
    idle1 = max(20, int(0.12 * n) + rng.randint(-5, 5))
    spool = max(15, int(0.10 * n) + rng.randint(-3, 3))
    cruise = max(80, int(0.45 * n) + rng.randint(-10, 10))
    spool_down = max(15, int(0.10 * n) + rng.randint(-3, 3))
    # Clamp so the schedule fits.
    used = idle1 + spool + cruise + spool_down
    if used >= n - 10:
        scale = (n - 15) / used
        idle1 = max(15, int(idle1 * scale))
        spool = max(10, int(spool * scale))
        cruise = max(40, int(cruise * scale))
        spool_down = max(10, int(spool_down * scale))
    cruise_start = idle1 + spool
    spool_down_start = cruise_start + cruise
    final_idle = spool_down_start + spool_down
    return idle1, cruise_start, spool_down_start, min(final_idle, n - 1)


def _phase_at(index: int, boundaries: Tuple[int, int, int, int]) -> Phase:
    idle1, cruise_start, spool_down_start, final_idle = boundaries
    if index < idle1:
        return "idle"
    if index < cruise_start:
        return "spool_up"
    if index < spool_down_start:
        return "cruise"
    if index < final_idle:
        return "spool_down"
    return "idle"


def _rpm_profile(
    n: int,
    boundaries: Tuple[int, int, int, int],
    rng: random.Random,
) -> List[float]:
    idle_rpm = rng.uniform(880.0, 940.0)
    cruise_rpm = rng.uniform(1500.0, 1700.0)
    idle1, cruise_start, spool_down_start, final_idle = boundaries
    profile: List[float] = []
    for i in range(n):
        if i < idle1:
            value = idle_rpm
        elif i < cruise_start:
            frac = (i - idle1) / max(1, cruise_start - idle1)
            value = idle_rpm + frac * (cruise_rpm - idle_rpm)
        elif i < spool_down_start:
            value = cruise_rpm
        elif i < final_idle:
            frac = (i - spool_down_start) / max(1, final_idle - spool_down_start)
            value = cruise_rpm + frac * (idle_rpm - cruise_rpm)
        else:
            value = idle_rpm
        profile.append(value)
    return profile


def _clone_run(source: SensorRun, run_id: str, partition: str) -> SensorRun:
    return SensorRun(
        run_id=run_id,
        source_run_id=source.source_run_id,
        partition=partition,
        sampling_interval_s=source.sampling_interval_s,
        timestamps_s=list(source.timestamps_s),
        phases=list(source.phases),
        samples=[list(row) for row in source.samples],
        fault=None,
        is_clean=True,
        notes=list(source.notes),
    )


def _inject_fault_variants(
    source: SensorRun,
    partition: str,
    config: BenchmarkConfig,
    rng: random.Random,
) -> List[SensorRun]:
    """Create labeled spike, drift, and freeze variants of a source run."""
    channel = rng.choice(list(CHANNELS))
    variants = [
        _apply_spike(source, partition, channel, config, rng),
        _apply_bias_drift(source, partition, channel, config, rng),
        _apply_freeze(source, partition, channel, config, rng, force_in_range=False),
    ]
    # Ensure at least one freeze sits inside the normal operating band.
    if channel == "voltage" or rng.random() < 0.35:
        in_range_channel = "voltage"
    else:
        in_range_channel = channel
    variants.append(
        _apply_freeze(
            source,
            partition,
            in_range_channel,
            config,
            rng,
            force_in_range=True,
        )
    )
    return variants


def _event_window(
    n: int,
    rng: random.Random,
    min_len: int,
    max_len: int,
    prefer_cruise: bool = True,
) -> Tuple[int, int]:
    """Choose a fault interval that preferably overlaps cruise."""
    length = rng.randint(min_len, max_len)
    # Prefer mid-run (cruise-heavy) so transitions remain available as hard negatives.
    lo = int(0.25 * n) if prefer_cruise else 10
    hi = max(lo + 1, int(0.75 * n) - length)
    start = rng.randint(lo, max(lo, hi))
    end = min(n - 1, start + length - 1)
    return start, end


def _apply_spike(
    source: SensorRun,
    partition: str,
    channel: str,
    _config: BenchmarkConfig,
    rng: random.Random,
) -> SensorRun:
    run = _clone_run(source, run_id=f"{source.run_id}_spike_{channel}", partition=partition)
    ch_idx = CHANNELS.index(channel)
    start, end = _event_window(run.n_samples, rng, min_len=2, max_len=5)
    # Large transient relative to channel scale.
    scales = {"rpm": 450.0, "temperature": 18.0, "pressure": 700.0, "voltage": 4.5}
    severity = scales[channel] * rng.uniform(0.8, 1.3)
    sign = 1.0 if rng.random() < 0.5 else -1.0
    for i in range(start, end + 1):
        run.samples[i][ch_idx] += sign * severity
    _requantize_channel(run, ch_idx, _config)
    run.fault = FaultEvent(
        fault_type="spike",
        channel=channel,
        start_idx=start,
        end_idx=end,
        severity=severity,
        description=f"Transient spike on {channel}",
    )
    run.is_clean = False
    run.notes = ["SIMULATION-BASED fault: transient spike"]
    return run


def _apply_bias_drift(
    source: SensorRun,
    partition: str,
    channel: str,
    _config: BenchmarkConfig,
    rng: random.Random,
) -> SensorRun:
    run = _clone_run(source, run_id=f"{source.run_id}_drift_{channel}", partition=partition)
    ch_idx = CHANNELS.index(channel)
    start, end = _event_window(run.n_samples, rng, min_len=40, max_len=90)
    scales = {"rpm": 220.0, "temperature": 10.0, "pressure": 350.0, "voltage": 2.0}
    severity = scales[channel] * rng.uniform(0.7, 1.2)
    sign = 1.0 if rng.random() < 0.5 else -1.0
    span = max(1, end - start)
    for i in range(start, end + 1):
        frac = (i - start) / span
        run.samples[i][ch_idx] += sign * severity * frac
    _requantize_channel(run, ch_idx, _config)
    run.fault = FaultEvent(
        fault_type="bias_drift",
        channel=channel,
        start_idx=start,
        end_idx=end,
        severity=severity,
        description=f"Gradual bias drift on {channel}",
    )
    run.is_clean = False
    run.notes = ["SIMULATION-BASED fault: gradual bias drift"]
    return run


def _apply_freeze(
    source: SensorRun,
    partition: str,
    channel: str,
    _config: BenchmarkConfig,
    rng: random.Random,
    force_in_range: bool,
) -> SensorRun:
    suffix = "freeze_inrange" if force_in_range else "freeze"
    run = _clone_run(
        source,
        run_id=f"{source.run_id}_{suffix}_{channel}",
        partition=partition,
    )
    ch_idx = CHANNELS.index(channel)
    start, end = _event_window(run.n_samples, rng, min_len=25, max_len=70)
    frozen_value = run.samples[start - 1][ch_idx] if start > 0 else run.samples[start][ch_idx]
    if force_in_range:
        # Pin to a clearly mid-band value so pointwise MAD should stay quiet.
        mid = {
            "rpm": 1550.0,
            "temperature": 78.0,
            "pressure": 3100.0,
            "voltage": 28.0,
        }[channel]
        frozen_value = mid
    if _config.quantize_to_resolution:
        frozen_value = quantize_value(frozen_value, SENSOR_RESOLUTION[channel])
    for i in range(start, end + 1):
        run.samples[i][ch_idx] = frozen_value
    severity = abs(frozen_value)
    run.fault = FaultEvent(
        fault_type="sensor_freeze",
        channel=channel,
        start_idx=start,
        end_idx=end,
        severity=severity,
        description=(
            f"Sensor freeze on {channel}"
            + (" (in-range value)" if force_in_range else "")
        ),
    )
    run.is_clean = False
    run.notes = [
        "SIMULATION-BASED fault: sensor frozen at last/fixed value",
        "in-range freeze" if force_in_range else "freeze may leave normal band",
    ]
    return run


def quantize_value(value: float, resolution: float) -> float:
    """Round ``value`` to the nearest multiple of ``resolution``.

    Uses Python 3 half-even rounding. A non-positive resolution leaves the
    value unchanged.
    """
    if resolution <= 0.0:
        return float(value)
    return round(float(value) / resolution) * resolution


def _requantize_channel(run: SensorRun, channel_index: int, config: BenchmarkConfig) -> None:
    """Snap one channel back onto the sensor grid after a fault offset."""
    if not config.quantize_to_resolution:
        return
    resolution = SENSOR_RESOLUTION[CHANNELS[channel_index]]
    for row in run.samples:
        row[channel_index] = quantize_value(row[channel_index], resolution)


def rows_from_runs(runs: Sequence[SensorRun]) -> List[List[float]]:
    """Flatten run samples into a list of feature rows."""
    rows: List[List[float]] = []
    for run in runs:
        rows.extend(run.samples)
    return rows
