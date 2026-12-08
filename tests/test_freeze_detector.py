"""Regression tests for the causal freeze rule and its validation split."""

from dataclasses import replace

from benchmark.config import SENSOR_RESOLUTION, BenchmarkConfig
from benchmark.evaluate import episodes_from_scores
from benchmark.freeze_detector import (
    FreezeDetector,
    FreezeSettings,
    count_true_runs,
    or_alert_scores,
    scan_channel,
)
from benchmark.freeze_study import (
    FALSE_ALERT_BUDGET,
    FRESH_SEED,
    choose_validation_settings,
    declared_settings,
    load_development_evidence,
)
from benchmark.generate import FaultEvent, SensorRun, generate_dataset, quantize_value


def _settings(**overrides: float) -> FreezeSettings:
    tolerances = {
        "rpm": 0.0,
        "temperature": 0.0,
        "pressure": 0.0,
        "voltage": 0.0,
    }
    duration = overrides.pop("min_duration_s", 10.0)
    max_gap_s = overrides.pop("max_gap_s", 1.5)
    for name, value in overrides.items():
        tolerances[name] = value
    return FreezeSettings(tolerances, duration, max_gap_s)


def _series_run(values_by_channel: dict, timestamps: list) -> SensorRun:
    rows = []
    width = len(timestamps)
    for index in range(width):
        row = [values_by_channel[name][index] for name in ("rpm", "temperature", "pressure", "voltage")]
        rows.append(row)
    return SensorRun(
        run_id="unit",
        source_run_id="unit",
        partition="test",
        sampling_interval_s=1.0,
        timestamps_s=list(timestamps),
        phases=["cruise"] * width,
        samples=rows,
        fault=None,
        is_clean=True,
    )


def _constant(value: float, count: int) -> list:
    return [value] * count


def test_duration_boundary_is_inclusive_at_the_threshold():
    times = [float(index) for index in range(31)]
    flags, _anchors = scan_channel(_constant(10.0, 31), times, 0.0, 30.0, 1.5)
    assert not any(flags[:30])
    assert flags[30] is True


def test_healthy_steady_variation_does_not_alert():
    times = [float(index) for index in range(40)]
    values = [0.0 if index % 2 == 0 else 1.0 for index in range(40)]
    flags, _anchors = scan_channel(values, times, 0.1, 5.0, 1.5)
    assert not any(flags)


def test_slow_drift_does_not_count_as_a_freeze():
    values = [index * 0.2 for index in range(40)]
    times = [float(index) for index in range(40)]
    flags, _anchors = scan_channel(values, times, 0.5, 10.0, 1.5)
    assert not any(flags)


def test_observation_gap_resets_the_candidate():
    times = [0, 1, 2, 3, 4, 20, 21, 22, 23, 24, 25]
    flags, _anchors = scan_channel(_constant(3.0, len(times)), [float(item) for item in times], 0.0, 5.0, 1.5)
    assert flags[4] is False
    assert flags[5] is False
    assert flags[-1] is True


def test_score_run_resets_state_between_runs():
    detector = FreezeDetector(_settings(min_duration_s=10.0))
    first = _series_run(
        {name: _constant(5.0, 31) for name in ("rpm", "temperature", "pressure", "voltage")},
        [float(index) for index in range(31)],
    )
    assert detector.score_run(first)[-1] == 1.0
    second_times = [float(index) for index in range(31, 39)]
    second = _series_run(
        {name: _constant(5.0, len(second_times)) for name in ("rpm", "temperature", "pressure", "voltage")},
        second_times,
    )
    assert not any(score > 0.0 for score in detector.score_run(second))


def test_future_readings_do_not_change_earlier_alerts():
    count = 40
    times = [float(index) for index in range(count)]
    channels = {name: _constant(4.0, count) for name in ("rpm", "temperature", "pressure", "voltage")}
    detector = FreezeDetector(_settings(min_duration_s=10.0))
    original = _series_run(channels, times)
    before = detector.score_run(original)
    changed = _series_run(
        {
            "rpm": _constant(4.0, count - 1) + [999.0],
            "temperature": channels["temperature"],
            "pressure": channels["pressure"],
            "voltage": channels["voltage"],
        },
        times,
    )
    after = detector.score_run(changed)
    assert before[:-1] == after[:-1]
    assert before[10] == 1.0


def test_labels_are_not_detector_inputs():
    times = [float(index) for index in range(20)]
    channels = {name: _constant(2.0, 20) for name in ("rpm", "temperature", "pressure", "voltage")}
    clean = _series_run(channels, times)
    labeled = _series_run(channels, times)
    labeled.fault = FaultEvent("sensor_freeze", "rpm", 0, 19, 1.0, "ignored")
    labeled.is_clean = False
    detector = FreezeDetector(_settings(min_duration_s=5.0))
    assert detector.score_run(clean) == detector.score_run(labeled)


def test_combined_or_merges_overlapping_alerts_into_one_episode():
    mad_scores = [0.0, 5.0, 5.0, 0.0, 0.0]
    freeze_scores = [0.0, 0.0, 1.0, 1.0, 0.0]
    combined = or_alert_scores(mad_scores, 1.0, freeze_scores)
    mad_episodes = episodes_from_scores("r", [1.0 if score > 1.0 else 0.0 for score in mad_scores], 0.0)
    freeze_episodes = episodes_from_scores("r", freeze_scores, 0.0)
    combined_episodes = episodes_from_scores("r", combined, 0.0)
    assert len(mad_episodes) == 1
    assert len(freeze_episodes) == 1
    assert len(combined_episodes) == 1
    assert (combined_episodes[0].start_idx, combined_episodes[0].end_idx) == (1, 3)
    assert count_true_runs([score > 0.0 for score in combined]) == 1


def test_quantized_healthy_and_frozen_samples_share_the_sensor_grid():
    config = replace(
        BenchmarkConfig(seed=3),
        n_source_runs=4,
        run_length=80,
        quantize_to_resolution=True,
        run_id_prefix="grid",
    )
    dataset = generate_dataset(config)
    for run in dataset.runs:
        for row in run.samples:
            for name, value in zip(("rpm", "temperature", "pressure", "voltage"), row):
                snapped = quantize_value(value, SENSOR_RESOLUTION[name])
                assert abs(value - snapped) < 1e-9
    frozen = next(run for run in dataset.runs if run.fault and run.fault.fault_type == "sensor_freeze")
    assert frozen.fault is not None
    index = ("rpm", "temperature", "pressure", "voltage").index(frozen.fault.channel)
    segment = [row[index] for row in frozen.samples[frozen.fault.start_idx:frozen.fault.end_idx + 1]]
    assert len(set(segment)) == 1


def test_declared_grid_includes_exact_code_and_budget():
    settings = declared_settings(1.5)
    assert FALSE_ALERT_BUDGET == 2.0
    assert FRESH_SEED != 42
    assert any(item.min_duration_s == 10.0 and item.tolerances["voltage"] == 0.0 for item in settings)


def test_validation_selection_ignores_the_test_partition():
    config = replace(
        BenchmarkConfig(seed=11),
        n_source_runs=8,
        run_length=80,
        quantize_to_resolution=True,
        run_id_prefix="sel",
    )
    dataset = generate_dataset(config)
    _mad, first = choose_validation_settings(dataset)
    for run in dataset.runs_in("test"):
        for row in run.samples:
            row[:] = [0.0, 0.0, 0.0, 0.0]
    _mad_again, second = choose_validation_settings(dataset)
    assert first["freeze"] == second["freeze"]
    assert first["combined"] == second["combined"]
    assert first["mad_baseline"]["threshold"] == second["mad_baseline"]["threshold"]


def test_development_evidence_matches_saved_seed_42_artifact():
    evidence = load_development_evidence()
    assert evidence["mad_sensor_freeze_missed"] == 12
    assert evidence["iforest_temporal_missed_events"] == 36
    assert evidence["iforest_temporal_total_events"] == 36
    assert float(evidence["mad_sensor_freeze_recall"]) < 1.0
