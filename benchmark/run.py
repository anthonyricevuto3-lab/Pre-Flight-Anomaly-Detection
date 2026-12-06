"""Run the full offline fault-detection benchmark.

Usage (from repository root):

  PowerShell:
    .\\.venv\\Scripts\\python.exe -m benchmark.run

  Linux / macOS:
    .venv/bin/python -m benchmark.run

Optional flags:
  --seed 42
  --smoke   (tiny deterministic corpus for CI)
  --out artifacts/benchmark
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Optional, Sequence

# Allow `python -m benchmark.run` without installing the package.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from benchmark.config import ARTIFACTS_DIR, DEFAULT_BENCHMARK_SEED, BenchmarkConfig  # noqa: E402
from benchmark.detectors import build_detectors  # noqa: E402
from benchmark.evaluate import DetectorMetrics, evaluate_detector, select_threshold  # noqa: E402
from benchmark.generate import generate_dataset  # noqa: E402
from benchmark.plot import write_replay_plot  # noqa: E402


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="SIMULATION-BASED fault detection benchmark")
    parser.add_argument("--seed", type=int, default=DEFAULT_BENCHMARK_SEED)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Tiny deterministic corpus for CI smoke testing",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=ARTIFACTS_DIR,
        help="Output directory for results JSON, table, and plot",
    )
    args = parser.parse_args(argv)

    config = BenchmarkConfig(seed=args.seed)
    if args.smoke:
        config = replace(
            config,
            seed=args.seed,
            n_source_runs=8,
            run_length=120,
            iforest_estimators=40,
        )

    dataset = generate_dataset(config)
    train_clean = dataset.clean_runs_in("train")
    assert train_clean, "expected nominal training runs"

    detectors = build_detectors(config)
    thresholds: Dict[str, float] = {}
    threshold_meta: Dict[str, Dict[str, object]] = {}
    fitted = []

    for detector in detectors:
        detector.fit(train_clean)
        threshold, source, notes = select_threshold(detector, dataset, config)
        thresholds[detector.name] = threshold
        threshold_meta[detector.name] = {
            "threshold": threshold,
            "source": source,
            "notes": notes,
        }
        fitted.append(detector)

    # Freeze thresholds before touching test metrics.
    val_metrics = [
        evaluate_detector(
            detector,
            dataset,
            thresholds[detector.name],
            str(threshold_meta[detector.name]["source"]),
            "val",
            notes=list(threshold_meta[detector.name]["notes"]),  # type: ignore[arg-type]
        )
        for detector in fitted
    ]
    test_metrics = [
        evaluate_detector(
            detector,
            dataset,
            thresholds[detector.name],
            str(threshold_meta[detector.name]["source"]),
            "test",
            notes=list(threshold_meta[detector.name]["notes"]),  # type: ignore[arg-type]
        )
        for detector in fitted
    ]

    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_path = out_dir / "replay_freeze.png"
    plot_meta = write_replay_plot(
        dataset,
        [(detector, thresholds[detector.name]) for detector in fitted],
        plot_path,
    )

    interpretation = _interpret(test_metrics, plot_meta)

    payload = {
        "simulation_label": "SIMULATION-BASED",
        "disclaimer": (
            "Metrics reflect synthetic sensor runs only. They are not "
            "operational aircraft performance and must not be presented as such."
        ),
        "seed": config.seed,
        "smoke": bool(args.smoke),
        "config": config.to_dict(),
        "dataset": dataset.summary(),
        "false_alert_budget_per_clean_hour": config.false_alert_budget_per_clean_hour,
        "threshold_selection": threshold_meta,
        "validation_metrics": [m.to_dict() for m in val_metrics],
        "test_metrics": [m.to_dict() for m in test_metrics],
        "comparison_table": _comparison_rows(test_metrics),
        "replay_plot": plot_meta,
        "interpretation": interpretation,
    }

    results_path = out_dir / "results.json"
    results_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    table_path = out_dir / "comparison_table.md"
    table_path.write_text(_markdown_table(test_metrics, config, dataset.summary()), encoding="utf-8")

    print(f"Wrote {results_path}")
    print(f"Wrote {table_path}")
    print(f"Wrote {plot_path}")
    print(_markdown_table(test_metrics, config, dataset.summary()))
    print("Interpretation:")
    for line in interpretation:
        print(f"- {line}")
    return 0


def _comparison_rows(metrics: Sequence[DetectorMetrics]) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for item in metrics:
        rows.append(
            {
                "detector": item.detector,
                "detected_events": f"{item.detected_events}/{item.total_events}",
                "recall": round(item.recall, 4),
                "recall_by_fault_type": {
                    key: round(value, 4) for key, value in item.recall_by_fault_type.items()
                },
                "false_alerts_per_clean_hour": round(item.false_alerts_per_clean_hour, 4),
                "clean_operating_hours": round(item.clean_operating_hours, 6),
                "missed_events": item.missed_events,
                "median_time_to_detection_s": (
                    None
                    if item.median_time_to_detection_s is None
                    else round(item.median_time_to_detection_s, 3)
                ),
                "threshold": item.threshold,
            }
        )
    return rows


def _markdown_table(
    metrics: List[DetectorMetrics],
    config: BenchmarkConfig,
    dataset_summary: Dict[str, object],
) -> str:
    lines = [
        "# SIMULATION-BASED detector comparison (held-out test)",
        "",
        f"- Dataset seed: `{config.seed}`",
        f"- Independent source runs: `{config.n_source_runs}`",
        f"- Split sizes (source runs): train/val/test ≈ "
        f"{config.train_fraction:.0%}/{config.val_fraction:.0%}/{config.test_fraction:.0%}",
        f"- False-alert budget (validation): "
        f"`{config.false_alert_budget_per_clean_hour}` episodes / clean hour",
        f"- Corpus summary: `{json.dumps(dataset_summary.get('partitions'))}`",
        "",
        "| Detector | Detected events | Recall | FA / clean hour | Clean hours | Missed | Median TTD (s) |",
        "|----------|-----------------|--------|-----------------|-------------|--------|----------------|",
    ]
    for item in metrics:
        ttd = (
            "n/a"
            if item.median_time_to_detection_s is None
            else f"{item.median_time_to_detection_s:.1f}"
        )
        lines.append(
            f"| `{item.detector}` | {item.detected_events}/{item.total_events} | "
            f"{item.recall:.3f} | {item.false_alerts_per_clean_hour:.3f} | "
            f"{item.clean_operating_hours:.4f} | {item.missed_events} | {ttd} |"
        )
    lines.append("")
    lines.append("Recall by fault type:")
    for item in metrics:
        parts = ", ".join(
            f"{name}={value:.3f}" for name, value in item.recall_by_fault_type.items()
        )
        lines.append(f"- `{item.detector}`: {parts}")
    lines.append("")
    return "\n".join(lines)


def _interpret(
    metrics: List[DetectorMetrics],
    plot_meta: Dict[str, object],
) -> List[str]:
    lines: List[str] = []
    ordered = sorted(metrics, key=lambda m: (m.recall, -m.false_alerts_per_clean_hour), reverse=True)
    best = ordered[0]
    lines.append(
        f"Highest test recall under frozen validation thresholds: `{best.detector}` "
        f"({best.detected_events}/{best.total_events}, "
        f"FA/h={best.false_alerts_per_clean_hour:.3f})."
    )

    mad = next(m for m in metrics if m.detector == "mad")
    temporal = next(m for m in metrics if m.detector == "iforest_temporal")
    raw = next(m for m in metrics if m.detector == "iforest_raw")

    if mad.recall >= max(raw.recall, temporal.recall) - 1e-12:
        lines.append(
            "MAD matched or beat Isolation Forest on overall test recall in this "
            "simulation; a simple robust baseline remains competitive for large "
            "magnitude deviations."
        )

    freeze_misses = mad.missed_by_fault_type.get("sensor_freeze", 0)
    if freeze_misses:
        lines.append(
            f"Failure case: MAD missed {freeze_misses} sensor_freeze event(s). "
            "Pointwise MAD cannot see an in-range frozen channel."
        )

    if temporal.false_alerts_per_clean_hour > raw.false_alerts_per_clean_hour + 1e-9:
        lines.append(
            "Rolling/temporal features produced more false-alert episodes per clean "
            "hour than raw Isolation Forest during normal transitions or steady "
            "segments in this simulation."
        )
    elif temporal.recall > raw.recall + 1e-9:
        lines.append(
            "Temporal features improved Isolation Forest recall versus raw channels "
            "on this simulated test set."
        )
    else:
        lines.append(
            "Temporal features did not improve overall Isolation Forest recall "
            "versus raw channels under the same false-alert budget."
        )

    alerts = plot_meta.get("alerts", {})
    if isinstance(alerts, dict):
        for name, info in alerts.items():
            if isinstance(info, dict) and info.get("status") == "miss":
                lines.append(
                    f"Replay plot: `{name}` missed the selected in-range freeze example."
                )
    lines.append(
        "These outcomes are simulation-based and can change with seed/config; "
        "they are not operational aircraft performance."
    )
    return lines


if __name__ == "__main__":
    raise SystemExit(main())
