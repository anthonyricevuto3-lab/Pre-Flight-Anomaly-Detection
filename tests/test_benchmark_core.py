"""Focused regression tests for the offline fault-detection benchmark."""

from dataclasses import replace

import pytest

from benchmark.config import BenchmarkConfig
from benchmark.evaluate import episodes_from_scores, match_events
from benchmark.features import CausalFeatureState
from benchmark.generate import FaultEvent, SensorRun, generate_dataset


def _small_config(seed: int = 42) -> BenchmarkConfig:
    return replace(
        BenchmarkConfig(seed=seed),
        n_source_runs=8,
        run_length=120,
    )


def test_split_isolation_keeps_derivatives_with_source():
    dataset = generate_dataset(_small_config(7))
    membership = {}
    for run in dataset.runs:
        source = run.source_run_id
        if source in membership:
            assert membership[source] == run.partition
        else:
            membership[source] = run.partition
    # Fitting surface: only clean train runs.
    assert dataset.clean_runs_in("train")
    assert all(run.is_clean for run in dataset.clean_runs_in("train"))


def test_seed_42_corpus_samples_stay_reproducible():
    dataset = generate_dataset(BenchmarkConfig(seed=42))
    original = next(run for run in dataset.runs if run.run_id == "src_000_clean")
    checksum = round(sum(sum(row) for row in original.samples), 6)
    assert checksum == 1507440.668831
    assert dataset.config.run_id_prefix == "src"
    assert dataset.config.quantize_to_resolution is False


def test_fault_injection_is_deterministic():
    a = generate_dataset(_small_config(99))
    b = generate_dataset(_small_config(99))
    assert [run.run_id for run in a.runs] == [run.run_id for run in b.runs]
    assert a.runs[3].samples == b.runs[3].samples
    assert a.runs[3].fault == b.runs[3].fault


def test_dataset_includes_clean_and_three_fault_families():
    dataset = generate_dataset(_small_config(42))
    assert any(run.is_clean for run in dataset.runs)
    types = {
        run.fault.fault_type
        for run in dataset.runs
        if run.fault is not None
    }
    assert types == {"spike", "bias_drift", "sensor_freeze"}
    assert any("in-range" in " ".join(run.notes) for run in dataset.runs if run.fault)


def test_event_matching_counts_overlap_once():
    run = SensorRun(
        run_id="demo",
        source_run_id="demo",
        partition="test",
        sampling_interval_s=1.0,
        timestamps_s=list(range(10)),
        phases=["cruise"] * 10,
        samples=[[0.0, 0.0, 0.0, 0.0]] * 10,
        fault=FaultEvent("spike", "rpm", 4, 6, 1.0, "demo"),
        is_clean=False,
    )
    # Two overlapping episodes; only the earliest should match.
    from benchmark.evaluate import AlertEpisode

    episodes = [
        AlertEpisode("demo", 3, 5),
        AlertEpisode("demo", 5, 8),
    ]
    results = match_events(run, episodes)
    assert len(results) == 1
    assert results[0].detected is True
    assert results[0].matched_episode == episodes[0]
    assert results[0].time_to_detection_s == 0.0


def test_episodes_merge_consecutive_alerts():
    episodes = episodes_from_scores("r1", [0.0, 2.0, 2.5, 0.1, 3.0], threshold=1.0)
    assert len(episodes) == 2
    assert (episodes[0].start_idx, episodes[0].end_idx) == (1, 2)
    assert (episodes[1].start_idx, episodes[1].end_idx) == (4, 4)


def test_causal_features_ignore_future_and_reset_between_runs():
    config = _small_config()
    state = CausalFeatureState(config)
    run_a = [[100.0, 70.0, 2500.0, 28.0] for _ in range(5)]
    run_a.append([100.0, 70.0, 2500.0, 40.0])  # late spike
    features_a = state.transform_run(run_a)
    # First row cannot depend on the late spike.
    assert features_a[0][0] == 100.0

    # Mutate a future value after scoring earlier rows: re-transform must match.
    run_b = [list(row) for row in run_a]
    early = state.transform_run(run_b[:3])
    run_b[-1][0] = 9999.0
    early_again = state.transform_run(run_b[:3])
    assert early == early_again

    # Reset between runs: second run starts with fresh time-since-change.
    second = state.transform_run([[100.0, 70.0, 2500.0, 28.0]])
    # time_since_change for rpm is the last of the three temporal features per channel.
    # Feature layout: 4 raw + (std, slope, tsc) * 4
    tsc_rpm = second[0][6]
    assert tsc_rpm == 0.0


def test_smoke_benchmark_runs(tmp_path):
    pytest.importorskip("sklearn")
    pytest.importorskip("matplotlib")
    from benchmark.run import main

    assert main(["--smoke", "--seed", "42", "--out", str(tmp_path)]) == 0
    assert (tmp_path / "results.json").exists()
    assert (tmp_path / "comparison_table.md").exists()
    assert (tmp_path / "replay_freeze.png").exists()
