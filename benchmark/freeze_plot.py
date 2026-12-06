"""Two-panel replay: in-range freeze versus a healthy steady period.

Selection rule (applied after settings are frozen, not used to choose them):

* Freeze panel: among fresh-test ``sensor_freeze`` runs whose notes say
  ``in-range``, pick the lexicographically smallest ``run_id``.
* Steady panel: among fresh-test clean runs, pick the lexicographically
  smallest ``run_id``, then the earliest longest ``cruise`` segment.
* Both panels use that freeze run's channel, the same sample count as the
  injected event, and one shared time and sensor scale.
* Tolerance and required duration are the freeze-rule settings selected for
  the combined detector on validation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from .config import CHANNEL_UNITS
from .freeze_detector import FreezeDetector, FreezeSettings
from .generate import BenchmarkDataset, SensorRun

STEADY_PHASE = "cruise"


def select_replay_pair(dataset: BenchmarkDataset) -> Tuple[SensorRun, SensorRun]:
    """Return ``(in_range_freeze_run, healthy_clean_run)`` by the documented rule."""
    freezes = [
        run
        for run in dataset.fault_runs_in("test")
        if run.fault is not None
        and run.fault.fault_type == "sensor_freeze"
        and any("in-range" in note for note in run.notes)
    ]
    assert freezes, "expected an in-range freeze in the fresh test partition"
    freeze_run = sorted(freezes, key=lambda run: run.run_id)[0]
    cleans = dataset.clean_runs_in("test")
    assert cleans, "expected clean test runs"
    steady_run = sorted(cleans, key=lambda run: run.run_id)[0]
    return freeze_run, steady_run


def write_freeze_replay(
    dataset: BenchmarkDataset,
    settings: FreezeSettings,
    output_path: Path,
) -> Dict[str, object]:
    """Write the two-panel SIMULATION figure and return selection metadata."""
    import warnings

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=DeprecationWarning, module=r"matplotlib\..*")
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

    freeze_run, steady_run = select_replay_pair(dataset)
    assert freeze_run.fault is not None
    channel = freeze_run.fault.channel
    channel_index = list(dataset.config.channels).index(channel)
    event_start = freeze_run.fault.start_idx
    event_end = freeze_run.fault.end_idx
    window = event_end - event_start + 1
    cruise_start, _cruise_len = _longest_cruise(steady_run)
    tolerance = settings.tolerances[channel]
    detector = FreezeDetector(settings)

    freeze_flags, freeze_anchors = detector.channel_trace(freeze_run, channel)
    steady_flags, steady_anchors = detector.channel_trace(steady_run, channel)
    freeze_series = [row[channel_index] for row in freeze_run.samples]
    steady_series = [row[channel_index] for row in steady_run.samples]

    freeze_x, freeze_y, freeze_lo, freeze_hi = _window_series(
        freeze_run, freeze_series, freeze_anchors, event_start, window, tolerance
    )
    steady_x, steady_y, steady_lo, steady_hi = _window_series(
        steady_run, steady_series, steady_anchors, cruise_start, window, tolerance
    )
    y_min = min(freeze_lo + freeze_y + steady_lo + steady_y)
    y_max = max(freeze_hi + freeze_y + steady_hi + steady_y)
    pad = 0.08 * (y_max - y_min) if y_max > y_min else 1.0
    ylim = (y_min - pad, y_max + pad)
    xlim = (0.0, max(freeze_x[-1], steady_x[-1]) if freeze_x and steady_x else 1.0)

    fig, axes = plt.subplots(2, 1, figsize=(10, 6.2), sharex=True, sharey=True, constrained_layout=True)
    onset = _onset_in_window(freeze_flags, event_start, event_end, freeze_run)
    steady_onset = _onset_in_window(
        steady_flags,
        cruise_start,
        min(cruise_start + window - 1, steady_run.n_samples - 1),
        steady_run,
    )
    _draw_panel(
        axes[0],
        freeze_x,
        freeze_y,
        freeze_lo,
        freeze_hi,
        f"in-range freeze {freeze_run.run_id} ({channel})",
        onset,
        settings.min_duration_s,
        tolerance,
    )
    event_end_x = freeze_x[min(window, len(freeze_x)) - 1]
    axes[0].axvspan(0.0, event_end_x, color="#c44e52", alpha=0.12, label="injected freeze")
    _draw_panel(
        axes[1],
        steady_x,
        steady_y,
        steady_lo,
        steady_hi,
        f"healthy cruise {steady_run.run_id} ({channel})",
        steady_onset,
        settings.min_duration_s,
        tolerance,
    )
    for axis in axes:
        axis.set_xlim(xlim)
        axis.set_ylim(ylim)
        axis.set_ylabel(f"{channel} ({CHANNEL_UNITS[channel]})")
        axis.legend(loc="upper right", fontsize=8)
    axes[1].set_xlabel("seconds from window start (SIMULATION)")
    fig.suptitle("SIMULATION: in-range freeze vs healthy steady")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=140)
    plt.close(fig)
    return {
        "selection_rule": (
            "test in-range sensor_freeze with smallest run_id; "
            "healthy panel is the smallest clean test run_id, earliest longest cruise; "
            "shared channel, sample count, time scale, and sensor scale"
        ),
        "settings_source": "combined detector freeze-rule settings chosen on validation",
        "freeze_run_id": freeze_run.run_id,
        "steady_run_id": steady_run.run_id,
        "channel": channel,
        "tolerance": tolerance,
        "min_duration_s": settings.min_duration_s,
        "freeze_alert": onset,
        "steady_alert": steady_onset,
        "output_path": str(output_path),
    }


def _draw_panel(
    axis: object,
    times: Sequence[float],
    values: Sequence[float],
    lower: Sequence[float],
    upper: Sequence[float],
    title: str,
    onset: Optional[Dict[str, float]],
    min_duration_s: float,
    tolerance: float,
) -> None:
    axis.plot(times, values, color="#1f4e79", linewidth=1.4, label="observed")  # type: ignore[attr-defined]
    axis.fill_between(  # type: ignore[attr-defined]
        list(times),
        list(lower),
        list(upper),
        color="#e9c46a",
        alpha=0.45,
        label=f"anchor ± {tolerance:g}",
    )
    duration_end = min(min_duration_s, times[-1] if times else 0.0)
    axis.annotate(  # type: ignore[attr-defined]
        "",
        xy=(duration_end, values[0] if values else 0.0),
        xytext=(0.0, values[0] if values else 0.0),
        arrowprops={"arrowstyle": "<->", "color": "#333333"},
    )
    axis.text(  # type: ignore[attr-defined]
        duration_end / 2.0 if duration_end else 0.0,
        values[0] if values else 0.0,
        f"required {min_duration_s:g}s",
        ha="center",
        va="bottom",
        fontsize=8,
        color="#333333",
    )
    if onset is None:
        axis.text(  # type: ignore[attr-defined]
            0.98,
            0.08,
            "no alert",
            transform=axis.transAxes,  # type: ignore[attr-defined]
            ha="right",
            color="#2a9d8f",
            fontsize=11,
            fontweight="bold",
        )
    else:
        axis.axvline(  # type: ignore[attr-defined]
            onset["relative_time_s"],
            color="#c44e52",
            linewidth=1.4,
            label="alert onset",
        )
    axis.set_title(title, loc="left", fontsize=10)  # type: ignore[attr-defined]


def _window_series(
    run: SensorRun,
    values: Sequence[float],
    anchors: Sequence[float],
    start: int,
    length: int,
    tolerance: float,
) -> Tuple[List[float], List[float], List[float], List[float]]:
    end = min(run.n_samples, start + length)
    origin = run.timestamps_s[start]
    times = [run.timestamps_s[index] - origin for index in range(start, end)]
    series = [values[index] for index in range(start, end)]
    lower = [anchors[index] - tolerance for index in range(start, end)]
    upper = [anchors[index] + tolerance for index in range(start, end)]
    return times, series, lower, upper


def _onset_in_window(
    flags: Sequence[bool],
    start: int,
    end: int,
    run: SensorRun,
) -> Optional[Dict[str, float]]:
    """Onset of the first alert episode that overlaps ``[start, end]``."""
    first: Optional[int] = None
    upper = min(end, len(flags) - 1)
    for index in range(start, upper + 1):
        if flags[index]:
            first = index
            break
    if first is None:
        return None
    onset = first
    while onset > 0 and flags[onset - 1]:
        onset -= 1
    return {
        "index": float(onset),
        "relative_time_s": run.timestamps_s[onset] - run.timestamps_s[start],
        "time_s": run.timestamps_s[onset],
    }


def _longest_cruise(run: SensorRun) -> Tuple[int, int]:
    """Return ``(start_idx, length)`` of the earliest longest cruise segment."""
    best_start = 0
    best_length = 0
    start: Optional[int] = None
    for index, phase in enumerate(run.phases + ["end"]):
        if phase == STEADY_PHASE and start is None:
            start = index
        elif phase != STEADY_PHASE and start is not None:
            length = index - start
            if length > best_length:
                best_start = start
                best_length = length
            start = None
    assert best_length > 0, "expected a cruise segment in the clean run"
    return best_start, best_length
