"""Labeled replay plot for one documented freeze example."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

from .detectors import DetectorAdapter
from .evaluate import episodes_from_scores
from .generate import BenchmarkDataset, SensorRun


def select_replay_run(dataset: BenchmarkDataset) -> SensorRun:
    """Select the replay example by a documented deterministic rule.

    Rule: among test-partition ``sensor_freeze`` runs whose notes mention
    ``in-range freeze``, choose the lexicographically smallest ``run_id``.
    If none exist, fall back to the lexicographically smallest test freeze.
    """
    test_freezes = [
        run
        for run in dataset.fault_runs_in("test")
        if run.fault is not None and run.fault.fault_type == "sensor_freeze"
    ]
    assert test_freezes, "expected at least one test freeze run"
    in_range = [run for run in test_freezes if any("in-range" in note for note in run.notes)]
    pool = in_range if in_range else test_freezes
    return sorted(pool, key=lambda run: run.run_id)[0]


def write_replay_plot(
    dataset: BenchmarkDataset,
    detectors: Sequence[Tuple[DetectorAdapter, float]],
    output_path: Path,
) -> Dict[str, object]:
    """Write a PNG replay plot and return selection metadata."""
    import warnings

    # matplotlib currently triggers a pyparsing deprecation on import.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="enablePackrat deprecated",
            category=DeprecationWarning,
        )
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

    run = select_replay_run(dataset)
    assert run.fault is not None
    channel = run.fault.channel
    ch_idx = list(dataset.config.channels).index(channel)
    series = [row[ch_idx] for row in run.samples]
    times = run.timestamps_s

    fig, axes = plt.subplots(
        1 + len(detectors),
        1,
        figsize=(10, 2.2 * (1 + len(detectors))),
        sharex=True,
        constrained_layout=True,
    )
    if len(detectors) == 0:
        axes = [axes]

    ax0 = axes[0]
    ax0.plot(times, series, color="#1f4e79", linewidth=1.4, label=channel)
    ax0.axvspan(
        times[run.fault.start_idx],
        times[run.fault.end_idx],
        color="#c44e52",
        alpha=0.25,
        label="injected freeze",
    )
    ax0.set_ylabel(f"{channel}")
    ax0.set_title(
        f"SIMULATION replay: {run.run_id} (in-range freeze on {channel})"
    )
    ax0.legend(loc="upper right", fontsize=8)

    alert_meta: Dict[str, object] = {}
    for axis, (detector, threshold) in zip(axes[1:], detectors):
        scores = detector.score_run(run)
        episodes = episodes_from_scores(run.run_id, scores, threshold)
        axis.plot(times, scores, color="#2a9d8f", linewidth=1.2, label="score")
        axis.axhline(threshold, color="#e76f51", linestyle="--", linewidth=1.0, label="threshold")
        axis.axvspan(
            times[run.fault.start_idx],
            times[run.fault.end_idx],
            color="#c44e52",
            alpha=0.18,
        )
        first_alert: Optional[int] = None
        for episode in episodes:
            if episode.end_idx >= run.fault.start_idx and episode.start_idx <= run.fault.end_idx:
                first_alert = max(episode.start_idx, run.fault.start_idx)
                # Earliest episode start that overlaps.
                first_alert = episode.start_idx
                break
        if first_alert is not None:
            axis.axvline(
                times[first_alert],
                color="#264653",
                linestyle="-",
                linewidth=1.4,
                label="first alert",
            )
            alert_meta[detector.name] = {
                "status": "detected",
                "first_alert_idx": first_alert,
                "first_alert_time_s": times[first_alert],
            }
        else:
            axis.text(
                0.98,
                0.85,
                "MISS",
                transform=axis.transAxes,
                ha="right",
                color="#c44e52",
                fontsize=11,
                fontweight="bold",
            )
            alert_meta[detector.name] = {"status": "miss"}
        axis.set_ylabel(detector.name)
        axis.legend(loc="upper right", fontsize=7)

    axes[-1].set_xlabel("time (s) — SIMULATION")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=140)
    plt.close(fig)

    return {
        "selection_rule": (
            "test sensor_freeze with in-range note; else any test freeze; "
            "lexicographically smallest run_id"
        ),
        "run_id": run.run_id,
        "channel": channel,
        "fault_start_idx": run.fault.start_idx,
        "fault_end_idx": run.fault.end_idx,
        "alerts": alert_meta,
        "output_path": str(output_path),
    }
