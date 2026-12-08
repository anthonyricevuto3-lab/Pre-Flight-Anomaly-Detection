"""Fresh-run evaluation of a persistence freeze rule. SIMULATION-BASED.

The seed-42 benchmark is development evidence only. This module declares
the new seed, split, candidate grid, selection rule, and false-alert budget
before any fresh test metric is computed. Settings are chosen on validation
runs; the test partition is scored once.

Run from the repository root:

  PowerShell:
    .\\.venv\\Scripts\\python.exe -m benchmark.freeze_study

  Linux:
    .venv/bin/python -m benchmark.freeze_study
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from benchmark.config import ARTIFACTS_DIR, SENSOR_RESOLUTION, BenchmarkConfig
from benchmark.detectors import MadDetector
from benchmark.evaluate import (
    MatchResult,
    episodes_from_scores,
    match_events,
    score_threshold_grid,
    select_threshold,
)
from benchmark.freeze_detector import (
    FreezeDetector,
    FreezeSettings,
    count_true_runs,
    earliest_new_same_channel_alert,
    or_alert_scores,
)
from benchmark.freeze_plot import write_freeze_replay
from benchmark.generate import BenchmarkDataset, SensorRun, generate_dataset

# Declared before any fresh test result is inspected.
FRESH_SEED: int = 20261205
N_SOURCE_RUNS: int = 400
RUN_ID_PREFIX: str = "fresh"
TRAIN_FRACTION: float = 0.50
VAL_FRACTION: float = 0.25
TEST_FRACTION: float = 0.25
FALSE_ALERT_BUDGET: float = 2.0
MIN_CLEAN_TEST_HOURS: float = 10.0
DURATION_CANDIDATES_S: Tuple[float, ...] = (10.0, 15.0, 20.0, 30.0)
TOLERANCE_CANDIDATES: Dict[str, Tuple[float, ...]] = {
    "rpm": (0.0, 1.0),
    "temperature": (0.0, 0.1),
    "pressure": (0.0, 0.1),
    "voltage": (0.0, 0.1),
}
MAX_GAP_FACTOR: float = 1.5
STEADY_PHASES = frozenset({"idle", "cruise"})
FREEZE_ARTIFACTS: Path = ARTIFACTS_DIR.parent / "benchmark_freeze"

GENERATOR_NOTES: Tuple[str, ...] = (
    "Injected freezes hold one exact quantized code for the whole event "
    "(no noise during the hold).",
    "Healthy samples, including steady idle and cruise, are rounded to that "
    "same sensor resolution before faults are injected.",
    "RPM noise is about 8 rpm and pressure noise about 18 PSI, both much "
    "larger than one resolution bin, so healthy steady periods on those "
    "channels rarely sit on one code. An exact freeze is easier to separate "
    "there than a stuck sensor that was already quiet.",
    "Voltage noise is about 0.04 V against a 0.1 V resolution, so healthy "
    "voltage can occupy one code for many seconds.",
    "Temperature noise is about 0.35 C against a 0.1 C bin.",
    "The seed-42 benchmark did not quantize. Exact float holds versus "
    "continuous noise made freezes unusually easy; that test set is "
    "development evidence only and is not reused here.",
    "The shortest injected freeze is 25 samples at 1 Hz (24 seconds from "
    "the first frozen sample to the last). A minimum duration longer than "
    "that span cannot overlap a minimum-length event whose anchor starts "
    "at the first frozen sample.",
)

SELECTION_RULE: str = (
    "On validation only, search the declared tolerance/duration grid. "
    "MAD baseline: existing rule, highest overall recall with false alerts "
    "per clean hour <= 2.0. Freeze alone: same budget, highest sensor_freeze "
    "recall, then higher overall recall, then lower false-alert rate, then "
    "longer duration, then smaller total tolerance. Combined: OR of a MAD "
    "threshold from the same score grid and a freeze setting; same objective "
    "and budget on the OR alert. A useful setting must meet the budget and "
    "detect at least one validation freeze. If none does, keep the longest "
    "duration and tightest tolerance that meets the budget and report that "
    "no useful setting was found. If none meets the budget, use the lowest "
    "false-alert candidate. The fresh test partition is not an input."
)


@dataclass
class ScoredSetting:
    """Validation score for one declared candidate. Not a test result."""

    settings: FreezeSettings
    mad_threshold: Optional[float]
    freeze_detected: int
    freeze_total: int
    events_detected: int
    events_total: int
    false_alert_episodes: int
    clean_hours: float

    @property
    def freeze_recall(self) -> float:
        if self.freeze_total == 0:
            return 0.0
        return self.freeze_detected / self.freeze_total

    @property
    def overall_recall(self) -> float:
        if self.events_total == 0:
            return 0.0
        return self.events_detected / self.events_total

    @property
    def fa_rate(self) -> float:
        if self.clean_hours <= 0.0:
            return float("inf")
        return self.false_alert_episodes / self.clean_hours


@dataclass
class _ValCache:
    clean_runs: List[SensorRun]
    fault_runs: List[SensorRun]
    mad_scores: Dict[str, List[float]]
    event_max_mad: Dict[str, float]
    clean_hours: float


def fresh_config() -> BenchmarkConfig:
    """Return the declared fresh-study configuration."""
    return BenchmarkConfig(
        seed=FRESH_SEED,
        n_source_runs=N_SOURCE_RUNS,
        run_id_prefix=RUN_ID_PREFIX,
        quantize_to_resolution=True,
        train_fraction=TRAIN_FRACTION,
        val_fraction=VAL_FRACTION,
        test_fraction=TEST_FRACTION,
        false_alert_budget_per_clean_hour=FALSE_ALERT_BUDGET,
    )


def declared_settings(max_gap_s: float) -> List[FreezeSettings]:
    """Cartesian product of the declared duration and tolerance candidates."""
    settings: List[FreezeSettings] = []
    for duration in DURATION_CANDIDATES_S:
        for rpm in TOLERANCE_CANDIDATES["rpm"]:
            for temperature in TOLERANCE_CANDIDATES["temperature"]:
                for pressure in TOLERANCE_CANDIDATES["pressure"]:
                    for voltage in TOLERANCE_CANDIDATES["voltage"]:
                        settings.append(
                            FreezeSettings(
                                tolerances={
                                    "rpm": rpm,
                                    "temperature": temperature,
                                    "pressure": pressure,
                                    "voltage": voltage,
                                },
                                min_duration_s=duration,
                                max_gap_s=max_gap_s,
                            )
                        )
    expected = len(DURATION_CANDIDATES_S)
    for options in TOLERANCE_CANDIDATES.values():
        expected *= len(options)
    assert len(settings) == expected, "candidate grid changed size"
    return settings


def load_development_evidence() -> Dict[str, object]:
    """Read the seed-42 artifact and record it as development evidence."""
    path = ARTIFACTS_DIR / "results.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    metrics = {row["detector"]: row for row in payload["test_metrics"]}
    mad = metrics["mad"]
    temporal = metrics["iforest_temporal"]
    freeze_missed = int(mad["missed_by_fault_type"]["sensor_freeze"])
    freeze_recall = float(mad["recall_by_fault_type"]["sensor_freeze"])
    temporal_missed = int(temporal["missed_events"])
    temporal_total = int(temporal["total_events"])
    assert int(payload["seed"]) == 42, "development artifact is not seed 42"
    assert freeze_missed == 12, "expected MAD to have missed 12 seed-42 freezes"
    assert freeze_recall < 1.0, "seed-42 MAD freeze recall was not a total miss"
    assert temporal_missed == temporal_total == 36, "expected temporal IF to miss all 36"
    return {
        "artifact": "artifacts/benchmark/results.json",
        "seed": 42,
        "role": "development evidence only; not used to choose freeze settings",
        "mad_sensor_freeze_missed": freeze_missed,
        "mad_sensor_freeze_recall": freeze_recall,
        "iforest_temporal_missed_events": temporal_missed,
        "iforest_temporal_total_events": temporal_total,
        "statement": (
            f"Seed-42 MAD missed {freeze_missed} sensor_freeze events "
            f"(freeze recall {freeze_recall:.3f}), so those misses are not "
            f"every freeze. Temporal Isolation Forest missed {temporal_missed} "
            f"of {temporal_total} test events."
        ),
    }


def choose_validation_settings(
    dataset: BenchmarkDataset,
) -> Tuple[MadDetector, Dict[str, object]]:
    """Fit MAD on nominal train and choose every threshold on validation."""
    config = dataset.config
    train = dataset.clean_runs_in("train")
    assert train, "nominal training runs are required"
    assert all(run.is_clean and run.partition == "train" for run in train)
    mad = MadDetector()
    mad.fit(train)
    threshold, source, notes = select_threshold(mad, dataset, config)
    selection = select_from_dataset(dataset, mad, threshold)
    selection["mad_baseline"] = {
        "threshold": threshold,
        "source": source,
        "notes": notes,
        "rule": "highest validation overall recall with FA/h <= budget",
    }
    return mad, selection


def select_from_dataset(
    dataset: BenchmarkDataset,
    mad: MadDetector,
    baseline_threshold: float,
) -> Dict[str, object]:
    """Choose freeze and combined settings from validation runs only."""
    cache = _validation_cache(dataset, mad)
    grid = score_threshold_grid(
        {run.run_id: cache.mad_scores[run.run_id] for run in cache.clean_runs},
        {run.run_id: cache.mad_scores[run.run_id] for run in cache.fault_runs},
    )
    if baseline_threshold not in grid:
        grid = sorted(set(grid) | {round(baseline_threshold, 10)}, reverse=True)
    max_gap_s = MAX_GAP_FACTOR * dataset.config.sampling_interval_s
    freeze_rows: List[ScoredSetting] = []
    combined_rows: List[ScoredSetting] = []
    for settings in declared_settings(max_gap_s):
        flags = _freeze_flags(settings, list(cache.clean_runs) + list(cache.fault_runs))
        freeze_rows.append(_score(cache, flags, settings, None))
        for mad_threshold in grid:
            combined_rows.append(_score(cache, flags, settings, mad_threshold))
    freeze_choice, freeze_source = _choose(freeze_rows, FALSE_ALERT_BUDGET)
    combined_choice, combined_source = _choose(combined_rows, FALSE_ALERT_BUDGET)
    return {
        "freeze": _choice_record(freeze_choice, freeze_source),
        "combined": _choice_record(combined_choice, combined_source),
        "candidates": {
            "freeze_settings": len(freeze_rows),
            "combined_pairs": len(combined_rows),
            "mad_thresholds": len(grid),
        },
    }


def main() -> int:
    """Run the declared fresh study once and write separate artifacts."""
    evidence = load_development_evidence()
    dataset = generate_dataset(fresh_config())
    _assert_fresh_design(dataset)
    print(
        f"Fresh SIMULATION corpus seed={dataset.seed} "
        f"prefix={dataset.config.run_id_prefix} "
        f"clean test hours={_clean_hours(dataset.clean_runs_in('test')):.4f}",
        flush=True,
    )
    print("Selecting MAD, freeze, and combined settings on validation only.", flush=True)
    mad, selection = choose_validation_settings(dataset)
    val_metrics = _confirm_validation(dataset, mad, selection)
    print(
        "Validation choice frozen. "
        f"freeze={selection['freeze']['source']} "
        f"combined={selection['combined']['source']}",
        flush=True,
    )
    print("Scoring the fresh test partition once.", flush=True)
    test_metrics, contrast = _evaluate_test(dataset, mad, selection)
    plot_path = FREEZE_ARTIFACTS / "replay_freeze_vs_steady.png"
    combined_settings = _settings_from_record(selection["combined"])
    plot_meta = write_freeze_replay(dataset, combined_settings, plot_path)
    payload = _payload(
        dataset, evidence, selection, val_metrics, test_metrics, contrast, plot_meta
    )
    table = _markdown_table(test_metrics, contrast, dataset)
    _write_outputs_final(payload, table)
    print(table, flush=True)
    return 0


def _assert_fresh_design(dataset: BenchmarkDataset) -> None:
    assert dataset.seed == FRESH_SEED
    assert dataset.seed != 42
    assert dataset.config.run_id_prefix == RUN_ID_PREFIX
    assert all(run.run_id.startswith("fresh_") for run in dataset.runs)
    hours = _nominal_hours(dataset.clean_runs_in("test"), dataset.config)
    assert hours >= MIN_CLEAN_TEST_HOURS
    assert (1.0 / hours) <= 0.1 + 1e-12
    partitions = dataset.summary()["partitions"]
    assert partitions["train"]["source_runs"] == 200
    assert partitions["val"]["source_runs"] == 100
    assert partitions["test"]["source_runs"] == 100
    assert partitions["test"]["clean_runs"] == 100


def _nominal_hours(runs: Sequence[SensorRun], config: BenchmarkConfig) -> float:
    return len(runs) * config.run_length * config.sampling_interval_s / 3600.0


def _clean_hours(runs: Sequence[SensorRun]) -> float:
    return float(sum(run.duration_hours for run in runs))


def _validation_cache(dataset: BenchmarkDataset, mad: MadDetector) -> _ValCache:
    clean = dataset.clean_runs_in("val")
    fault = dataset.fault_runs_in("val")
    mad_scores = {run.run_id: mad.score_run(run) for run in list(clean) + list(fault)}
    event_max: Dict[str, float] = {}
    for run in fault:
        assert run.fault is not None
        window = mad_scores[run.run_id][run.fault.start_idx:run.fault.end_idx + 1]
        event_max[run.run_id] = max(window) if window else float("-inf")
    return _ValCache(
        clean_runs=clean,
        fault_runs=fault,
        mad_scores=mad_scores,
        event_max_mad=event_max,
        clean_hours=_clean_hours(clean),
    )


def _freeze_flags(settings: FreezeSettings, runs: Sequence[SensorRun]) -> Dict[str, List[bool]]:
    detector = FreezeDetector(settings)
    flags: Dict[str, List[bool]] = {}
    for run in runs:
        flags[run.run_id] = [score > 0.0 for score in detector.score_run(run)]
    return flags


def _score(
    cache: _ValCache,
    flags: Dict[str, List[bool]],
    settings: FreezeSettings,
    mad_threshold: Optional[float],
) -> ScoredSetting:
    episodes = 0
    for run in cache.clean_runs:
        episodes += _episode_count(
            flags[run.run_id],
            cache.mad_scores[run.run_id],
            mad_threshold,
        )
    freeze_detected = 0
    freeze_total = 0
    events_detected = 0
    for run in cache.fault_runs:
        assert run.fault is not None
        hit = _event_detected(
            flags[run.run_id],
            cache.event_max_mad[run.run_id],
            mad_threshold,
            run.fault.start_idx,
            run.fault.end_idx,
        )
        events_detected += int(hit)
        if run.fault.fault_type == "sensor_freeze":
            freeze_total += 1
            freeze_detected += int(hit)
    return ScoredSetting(
        settings=settings,
        mad_threshold=mad_threshold,
        freeze_detected=freeze_detected,
        freeze_total=freeze_total,
        events_detected=events_detected,
        events_total=len(cache.fault_runs),
        false_alert_episodes=episodes,
        clean_hours=cache.clean_hours,
    )


def _episode_count(
    freeze_flags: Sequence[bool],
    mad_scores: Sequence[float],
    mad_threshold: Optional[float],
) -> int:
    if mad_threshold is None:
        return count_true_runs(freeze_flags)
    alerts = [
        flag or mad_score > mad_threshold
        for flag, mad_score in zip(freeze_flags, mad_scores)
    ]
    return count_true_runs(alerts)


def _event_detected(
    freeze_flags: Sequence[bool],
    max_mad: float,
    mad_threshold: Optional[float],
    start: int,
    end: int,
) -> bool:
    if any(freeze_flags[start:end + 1]):
        return True
    if mad_threshold is None:
        return False
    return max_mad > mad_threshold


def _choose(rows: Sequence[ScoredSetting], budget: float) -> Tuple[ScoredSetting, str]:
    assert rows, "selection grid must not be empty"
    useful = [row for row in rows if row.fa_rate <= budget and row.freeze_recall > 0.0]
    feasible = [row for row in rows if row.fa_rate <= budget]
    if useful:
        return max(useful, key=_useful_key), "validation_budget"
    if feasible:
        return max(feasible, key=_conservative_key), "validation_no_useful_setting"
    fallback = min(rows, key=lambda row: (row.fa_rate, -row.settings.min_duration_s))
    return fallback, "validation_fallback_conservative"


def _useful_key(row: ScoredSetting) -> Tuple[float, ...]:
    threshold = 0.0 if row.mad_threshold is None else row.mad_threshold
    return (
        row.freeze_recall,
        row.overall_recall,
        -row.fa_rate,
        row.settings.min_duration_s,
        -float(row.settings.to_dict()["tolerance_sum"]),
        threshold,
    )


def _conservative_key(row: ScoredSetting) -> Tuple[float, ...]:
    return (
        row.settings.min_duration_s,
        -float(row.settings.to_dict()["tolerance_sum"]),
        -row.fa_rate,
    )


def _choice_record(row: ScoredSetting, source: str) -> Dict[str, object]:
    return {
        "source": source,
        "useful": source == "validation_budget",
        "settings": row.settings.to_dict(),
        "mad_threshold": row.mad_threshold,
        "validation_counter": {
            "freeze_detected": row.freeze_detected,
            "freeze_total": row.freeze_total,
            "events_detected": row.events_detected,
            "events_total": row.events_total,
            "false_alert_episodes": row.false_alert_episodes,
            "clean_hours": row.clean_hours,
            "false_alerts_per_clean_hour": row.fa_rate,
        },
    }


def _confirm_validation(
    dataset: BenchmarkDataset,
    mad: MadDetector,
    selection: Dict[str, object],
) -> Dict[str, object]:
    """Re-score the chosen points with the shared episode matcher."""
    clean = dataset.clean_runs_in("val")
    fault = dataset.fault_runs_in("val")
    published = _publish_trio(clean, fault, mad, selection)
    _assert_counter_matches(selection["freeze"], published["freeze"])
    _assert_counter_matches(selection["combined"], published["combined"])
    return published


def _evaluate_test(
    dataset: BenchmarkDataset,
    mad: MadDetector,
    selection: Dict[str, object],
) -> Tuple[Dict[str, object], Dict[str, object]]:
    clean = dataset.clean_runs_in("test")
    fault = dataset.fault_runs_in("test")
    published = _publish_trio(clean, fault, mad, selection)
    contrast = _contrast(
        published["mad"]["matches"],
        published["combined"]["matches"],
        int(published["mad"]["false_alert_episodes"]),
        int(published["combined"]["false_alert_episodes"]),
    )
    return published, contrast


def _publish_trio(
    clean: Sequence[SensorRun],
    fault: Sequence[SensorRun],
    mad: MadDetector,
    selection: Dict[str, object],
) -> Dict[str, object]:
    runs = list(clean) + list(fault)
    mad_threshold = float(selection["mad_baseline"]["threshold"])  # type: ignore[index]
    freeze_settings = _settings_from_record(selection["freeze"])
    combined_settings = _settings_from_record(selection["combined"])
    combined_threshold = selection["combined"]["mad_threshold"]  # type: ignore[index]
    assert isinstance(combined_threshold, float)
    mad_scores, freeze_scores = _component_scores(runs, mad, freeze_settings)
    _mad_only, combined_freeze_scores = _component_scores(runs, mad, combined_settings)
    combined_scores = {
        run.run_id: or_alert_scores(
            mad_scores[run.run_id],
            combined_threshold,
            combined_freeze_scores[run.run_id],
        )
        for run in runs
    }
    published = {
        "mad": _publish("mad", mad_scores, mad_threshold, clean, fault),
        "freeze": _publish("freeze", freeze_scores, 0.0, clean, fault),
        "combined": _publish("combined", combined_scores, 0.0, clean, fault),
    }
    published["freeze"]["same_channel_persistence"] = _same_channel_report(
        fault, FreezeDetector(freeze_settings)
    )
    published["combined"]["same_channel_persistence"] = _same_channel_report(
        fault, FreezeDetector(combined_settings)
    )
    return published


def _component_scores(
    runs: Sequence[SensorRun],
    mad: MadDetector,
    settings: FreezeSettings,
) -> Tuple[Dict[str, List[float]], Dict[str, List[float]]]:
    detector = FreezeDetector(settings)
    mad_scores: Dict[str, List[float]] = {}
    freeze_scores: Dict[str, List[float]] = {}
    for run in runs:
        mad_scores[run.run_id] = mad.score_run(run)
        freeze_scores[run.run_id] = detector.score_run(run)
    return mad_scores, freeze_scores


def _publish(
    name: str,
    scores: Dict[str, List[float]],
    threshold: float,
    clean: Sequence[SensorRun],
    fault: Sequence[SensorRun],
) -> Dict[str, object]:
    matches: Dict[str, MatchResult] = {}
    false_alerts = 0
    steady_false_alerts = 0
    for run in clean:
        episodes = episodes_from_scores(run.run_id, scores[run.run_id], threshold)
        false_alerts += len(episodes)
        steady_false_alerts += _steady_episodes(run, episodes)
    for run in fault:
        episodes = episodes_from_scores(run.run_id, scores[run.run_id], threshold)
        found = match_events(run, episodes)
        assert len(found) == 1, "each fault run carries one event"
        matches[run.run_id] = found[0]
    counts = _counts(matches)
    freeze_delays = [
        match.time_to_detection_s
        for match in matches.values()
        if match.fault_type == "sensor_freeze"
        and match.detected
        and match.time_to_detection_s is not None
    ]
    clean_hours = _clean_hours(clean)
    steady_hours = _steady_hours(clean)
    freeze_total = counts["sensor_freeze"]["total"]
    freeze_detected = counts["sensor_freeze"]["detected"]
    return {
        "detector": name,
        "alert_threshold": threshold,
        "counts": counts,
        "false_alert_episodes": false_alerts,
        "clean_operating_hours": clean_hours,
        "false_alerts_per_clean_hour": (false_alerts / clean_hours) if clean_hours else None,
        "steady_false_alert_episodes": steady_false_alerts,
        "healthy_steady_hours": steady_hours,
        "freeze_detected": freeze_detected,
        "freeze_missed": freeze_total - freeze_detected,
        "freeze_total": freeze_total,
        "median_freeze_detection_delay_s": _median(freeze_delays),
        "matches": matches,
    }


def _same_channel_report(
    fault_runs: Sequence[SensorRun],
    detector: FreezeDetector,
) -> Dict[str, object]:
    """Count new persistence alerts on the injected channel.

    This is separate from event-level overlap. An alert that started on
    another channel, or that was already active before labeled onset, does
    not add to the numerator.
    """
    delays: List[float] = []
    total = 0
    example: Optional[Dict[str, object]] = None
    for run in fault_runs:
        if run.fault is None or run.fault.fault_type != "sensor_freeze":
            continue
        total += 1
        delay = _same_channel_delay(run, detector)
        if delay is None:
            continue
        delays.append(delay)
        if delay < detector.settings.min_duration_s and _example_is_earlier(example, run.run_id):
            example = _timing_example(run, detector, delay)
    return {
        "definition": (
            "A freeze counts when a new persistence episode starts on the "
            "injected channel at or after labeled onset and at or before "
            "event end. An episode already active at onset counts only if "
            "it starts exactly at onset."
        ),
        "numerator": len(delays),
        "denominator": total,
        "delay_distribution_s": _delay_distribution(delays),
        "timing_example": example,
    }


def _same_channel_delay(run: SensorRun, detector: FreezeDetector) -> Optional[float]:
    assert run.fault is not None
    episodes = detector.channel_episodes(run)
    return earliest_new_same_channel_alert(
        episodes,
        run.fault.channel,
        run.fault.start_idx,
        run.fault.end_idx,
        run.sampling_interval_s,
    )


def _example_is_earlier(example: Optional[Dict[str, object]], run_id: str) -> bool:
    if example is None:
        return True
    current = example.get("run_id")
    return not isinstance(current, str) or run_id < current


def _timing_example(run: SensorRun, detector: FreezeDetector, delay_s: float) -> Dict[str, object]:
    """Document one case where the anchor starts before the labeled onset."""
    assert run.fault is not None
    flags, anchors = detector.channel_trace(run, run.fault.channel)
    alert_idx = run.fault.start_idx + int(round(delay_s / run.sampling_interval_s))
    anchor_idx = alert_idx
    while anchor_idx > 0 and anchors[anchor_idx - 1] == anchors[alert_idx]:
        anchor_idx -= 1
    return {
        "selection_rule": (
            "smallest run_id in the scored partition whose same-channel delay "
            "is shorter than the configured hold"
        ),
        "run_id": run.run_id,
        "channel": run.fault.channel,
        "sampling_interval_s": run.sampling_interval_s,
        "first_constant_time_s": run.timestamps_s[anchor_idx],
        "labeled_onset_time_s": run.timestamps_s[run.fault.start_idx],
        "alert_time_s": run.timestamps_s[alert_idx],
        "delay_s": delay_s,
        "elapsed_from_first_constant_s": (
            run.timestamps_s[alert_idx] - run.timestamps_s[anchor_idx]
        ),
        "alert_is_on": bool(flags[alert_idx]),
    }


def _delay_distribution(delays: Sequence[float]) -> Dict[str, int]:
    distribution: Dict[str, int] = {}
    for delay in sorted(delays):
        key = str(int(delay)) if float(delay).is_integer() else f"{delay:g}"
        distribution[key] = distribution.get(key, 0) + 1
    return distribution


def _counts(matches: Dict[str, MatchResult]) -> Dict[str, Dict[str, int]]:
    counts = {
        "spike": {"detected": 0, "total": 0},
        "bias_drift": {"detected": 0, "total": 0},
        "sensor_freeze": {"detected": 0, "total": 0},
    }
    for match in matches.values():
        counts[match.fault_type]["total"] += 1
        if match.detected:
            counts[match.fault_type]["detected"] += 1
    return counts


def _steady_episodes(run: SensorRun, episodes: Sequence[object]) -> int:
    count = 0
    for episode in episodes:
        start = int(episode.start_idx)  # type: ignore[attr-defined]
        end = int(episode.end_idx)  # type: ignore[attr-defined]
        if all(run.phases[index] in STEADY_PHASES for index in range(start, end + 1)):
            count += 1
    return count


def _steady_hours(runs: Sequence[SensorRun]) -> float:
    seconds = 0.0
    for run in runs:
        for phase in run.phases:
            if phase in STEADY_PHASES:
                seconds += run.sampling_interval_s
    return seconds / 3600.0


def _contrast(
    mad_matches: Dict[str, MatchResult],
    combined_matches: Dict[str, MatchResult],
    mad_false_alerts: int,
    combined_false_alerts: int,
) -> Dict[str, object]:
    extra = {"spike": 0, "bias_drift": 0, "sensor_freeze": 0}
    delays: List[float] = []
    for run_id, mad_match in mad_matches.items():
        combined_match = combined_matches[run_id]
        if combined_match.detected and not mad_match.detected:
            extra[mad_match.fault_type] += 1
            if (
                mad_match.fault_type == "sensor_freeze"
                and combined_match.time_to_detection_s is not None
            ):
                delays.append(float(combined_match.time_to_detection_s))
    return {
        "additional_detected_by_type": extra,
        "additional_freezes_caught": extra["sensor_freeze"],
        "median_delay_s_of_additional_freezes": _median(delays),
        "mad_false_alert_episodes": mad_false_alerts,
        "combined_false_alert_episodes": combined_false_alerts,
        "additional_false_alert_episodes": combined_false_alerts - mad_false_alerts,
    }


def _assert_counter_matches(choice: object, published: object) -> None:
    assert isinstance(choice, dict)
    assert isinstance(published, dict)
    counter = choice["validation_counter"]
    assert isinstance(counter, dict)
    assert counter["false_alert_episodes"] == published["false_alert_episodes"]
    assert counter["freeze_detected"] == published["freeze_detected"]
    assert counter["freeze_total"] == published["freeze_total"]


def _settings_from_record(record: object) -> FreezeSettings:
    assert isinstance(record, dict)
    raw = record["settings"]
    assert isinstance(raw, dict)
    tolerances = raw["tolerances"]
    assert isinstance(tolerances, dict)
    return FreezeSettings(
        tolerances={str(name): float(tolerances[name]) for name in tolerances},
        min_duration_s=float(raw["min_duration_s"]),
        max_gap_s=float(raw["max_gap_s"]),
    )


def _median(values: Sequence[float]) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2 == 1:
        return float(ordered[mid])
    return float(0.5 * (ordered[mid - 1] + ordered[mid]))


def _payload(
    dataset: BenchmarkDataset,
    evidence: Dict[str, object],
    selection: Dict[str, object],
    val_metrics: Dict[str, object],
    test_metrics: Dict[str, object],
    contrast: Dict[str, object],
    plot_meta: Dict[str, object],
) -> Dict[str, object]:
    return {
        "simulation_label": "SIMULATION-BASED",
        "disclaimer": (
            "Fresh-run metrics are synthetic. They are not operational "
            "aircraft performance. The seed-42 test set was not used to "
            "choose these settings and was not re-scored here."
        ),
        "protocol": _protocol(dataset),
        "development_evidence": evidence,
        "generator_distinguishability": list(GENERATOR_NOTES),
        "sensor_resolution": dict(SENSOR_RESOLUTION),
        "dataset": dataset.summary(),
        "selection_rule": SELECTION_RULE,
        "validation_selection": _selection_for_json(selection),
        "validation_metrics": _metrics_for_json(val_metrics),
        "test_metrics": _metrics_for_json(test_metrics),
        "combined_versus_mad": contrast,
        "replay_plot": plot_meta,
        "interpretation": _interpret(selection, test_metrics, contrast),
    }


def _protocol(dataset: BenchmarkDataset) -> Dict[str, object]:
    clean = dataset.clean_runs_in("test")
    return {
        "seed": FRESH_SEED,
        "run_id_prefix": RUN_ID_PREFIX,
        "disjoint_from_seed_42_ids": True,
        "n_source_runs": N_SOURCE_RUNS,
        "split": {
            "train": TRAIN_FRACTION,
            "val": VAL_FRACTION,
            "test": TEST_FRACTION,
        },
        "false_alert_budget_per_clean_hour": FALSE_ALERT_BUDGET,
        "duration_candidates_s": list(DURATION_CANDIDATES_S),
        "tolerance_candidates": {key: list(value) for key, value in TOLERANCE_CANDIDATES.items()},
        "max_gap_factor": MAX_GAP_FACTOR,
        "quantize_to_resolution": True,
        "clean_test_hours_nominal": _nominal_hours(clean, dataset.config),
        "one_false_alert_changes_rate_by": 1.0 / _nominal_hours(clean, dataset.config),
        "declared_before_test_inspection": True,
    }


def _selection_for_json(selection: Dict[str, object]) -> Dict[str, object]:
    return {
        "mad_baseline": selection["mad_baseline"],
        "freeze": selection["freeze"],
        "combined": selection["combined"],
        "candidates": selection["candidates"],
    }


def _metrics_for_json(metrics: Dict[str, object]) -> Dict[str, object]:
    exported: Dict[str, object] = {}
    for name, row in metrics.items():
        assert isinstance(row, dict)
        exported[name] = {key: value for key, value in row.items() if key != "matches"}
    return exported


def _interpret(
    selection: Dict[str, object],
    test_metrics: Dict[str, object],
    contrast: Dict[str, object],
) -> List[str]:
    lines = [
        "All figures are SIMULATION-BASED and are not operational aircraft performance.",
        str(load_development_evidence()["statement"]),
    ]
    freeze_choice = selection["freeze"]
    combined_choice = selection["combined"]
    assert isinstance(freeze_choice, dict) and isinstance(combined_choice, dict)
    if not freeze_choice["useful"]:
        lines.append(
            "No freeze-only setting met the validation false-alert budget while "
            "detecting a freeze. The reported freeze detector is that fallback."
        )
    if not combined_choice["useful"]:
        lines.append(
            "No combined setting met the validation false-alert budget while "
            "detecting a freeze. The reported combination is that fallback."
        )
    lines.append(_result_sentence(test_metrics, contrast))
    steady = test_metrics["freeze"]
    assert isinstance(steady, dict)
    lines.append(
        "Healthy steady false alerts count only episodes whose samples are "
        f"entirely idle or cruise. Freeze-only steady episodes: "
        f"{steady['steady_false_alert_episodes']} over "
        f"{float(steady['healthy_steady_hours']):.4f} steady hours."
    )
    lines.append(GENERATOR_NOTES[0])
    lines.append(GENERATOR_NOTES[2])
    return lines


def _result_sentence(test_metrics: Dict[str, object], contrast: Dict[str, object]) -> str:
    mad = test_metrics["mad"]
    combined = test_metrics["combined"]
    assert isinstance(mad, dict) and isinstance(combined, dict)
    delay = contrast["median_delay_s_of_additional_freezes"]
    delay_text = "n/a" if delay is None else f"{float(delay):.1f} s"
    return (
        "On the fresh test runs the combined detector caught "
        f"{contrast['additional_freezes_caught']} freezes that MAD missed "
        f"(median delay {delay_text}) and changed the false-alert episode "
        f"count by {contrast['additional_false_alert_episodes']} "
        f"({mad['false_alert_episodes']} MAD vs "
        f"{combined['false_alert_episodes']} combined) over "
        f"{float(mad['clean_operating_hours']):.4f} clean hours."
    )


def _markdown_table(
    test_metrics: Dict[str, object],
    contrast: Dict[str, object],
    dataset: BenchmarkDataset,
) -> str:
    hours = _nominal_hours(dataset.clean_runs_in("test"), dataset.config)
    lines = [
        "# SIMULATION-BASED freeze rule (fresh test, seed 20261205)",
        "",
        f"- Independent source runs: `{N_SOURCE_RUNS}` (`fresh_*`, disjoint from `src_*`)",
        "- Split by source run before faults: train/val/test = 200/100/100",
        f"- Clean test hours: `{hours:.4f}` (one false alert changes the rate by "
        f"`{1.0 / hours:.4f}`/h)",
        f"- Validation false-alert budget: `{FALSE_ALERT_BUDGET}` episodes / clean hour",
        "",
        "| Detector | Spike | Drift | Freeze | FA episodes | Clean h | FA/h | "
        "Steady FA | Steady h | Freeze delay (s) | Freezes missed |",
        "|----------|-------|-------|--------|-------------|---------|------|"
        "-----------|----------|------------------|----------------|",
    ]
    for name in ("mad", "freeze", "combined"):
        row = test_metrics[name]
        assert isinstance(row, dict)
        lines.append(_markdown_row(row))
    lines.append("")
    for name in ("freeze", "combined"):
        row = test_metrics[name]
        assert isinstance(row, dict)
        lines.append(_same_channel_line(row))
    delay = contrast["median_delay_s_of_additional_freezes"]
    delay_text = "n/a" if delay is None else f"{float(delay):.1f} s"
    extra = contrast["additional_false_alert_episodes"]
    lines.extend([
        "",
        (
            f"Combined minus MAD: {contrast['additional_freezes_caught']} additional "
            f"freezes (median delay {delay_text}), "
            f"{contrast['additional_detected_by_type']}, "
            f"false-alert episodes {int(extra):+d}."
        ),
        "",
    ])
    return "\n".join(lines)


def _markdown_row(row: Dict[str, object]) -> str:
    counts = row["counts"]
    assert isinstance(counts, dict)
    delay = row["median_freeze_detection_delay_s"]
    delay_text = "n/a" if delay is None else f"{float(delay):.1f}"
    fa_rate = row["false_alerts_per_clean_hour"]
    fa_text = "n/a" if fa_rate is None else f"{float(fa_rate):.3f}"
    return (
        f"| `{row['detector']}` | {_pair(counts['spike'])} | {_pair(counts['bias_drift'])} | "
        f"{_pair(counts['sensor_freeze'])} | {row['false_alert_episodes']} | "
        f"{float(row['clean_operating_hours']):.4f} | {fa_text} | "
        f"{row['steady_false_alert_episodes']} | {float(row['healthy_steady_hours']):.4f} | "
        f"{delay_text} | {row['freeze_missed']} |"
    )


def _same_channel_line(row: Dict[str, object]) -> str:
    report = row.get("same_channel_persistence")
    if not isinstance(report, dict):
        return ""
    overlap = row.get("freeze_detected")
    total = row.get("freeze_total")
    distribution = report.get("delay_distribution_s")
    return (
        f"- `{row['detector']}` event overlap {overlap}/{total}; "
        f"new same-channel persistence {report['numerator']}/{report['denominator']}; "
        f"same-channel delays (s): {distribution}"
    )


def _pair(count: object) -> str:
    assert isinstance(count, dict)
    return f"{count['detected']}/{count['total']}"


def _write_outputs_final(
    payload: Dict[str, object],
    table: str,
) -> None:
    FREEZE_ARTIFACTS.mkdir(parents=True, exist_ok=True)
    (FREEZE_ARTIFACTS / "results.json").write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )
    (FREEZE_ARTIFACTS / "comparison_table.md").write_text(table, encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
