"""Alert episodes, event matching, threshold selection, and metrics.

Evaluation rules (frozen before test evaluation):

Alert episode
    Consecutive samples whose score is strictly greater than the detector
    threshold form one episode. A single-sample alert is one episode.
    Episodes do not merge across run boundaries.

Event matching
    Each labeled fault event may be credited to at most one overlapping
    alert episode. An episode matches an event when their sample-index
    intervals overlap (inclusive). Among candidate episodes for an event,
    the earliest-starting episode is chosen. An episode may match at most
    one event (greedy earliest-event order).

Early alerts
    An episode that starts before the event but overlaps it still counts
    as a detection; time-to-detection is max(0, first_alert_idx - start).

Repeated alerts
    Extra overlapping episodes after the first match do not earn additional
    credit. A permanently active alarm that begins before the first fault
    and never clears can match at most one event in that run.

False alerts
    On clean runs only, every alert episode is a false alert. The rate is
    false-alert episodes divided by total clean operating hours in the
    evaluated partition.

Misses
    Fault events with no matched episode are misses.

Threshold selection
    On validation data, choose the highest-recall threshold (among a
    discrete grid) that keeps false alerts per clean hour at or below the
    configured budget. If no threshold meets the budget, use the most
    conservative grid value (fewest false alerts) and record that fact.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from .config import BenchmarkConfig, DEFAULT_CONFIG
from .detectors import DetectorAdapter
from .generate import BenchmarkDataset, SensorRun


@dataclass
class AlertEpisode:
    run_id: str
    start_idx: int
    end_idx: int


@dataclass
class MatchResult:
    event_run_id: str
    fault_type: str
    channel: str
    detected: bool
    time_to_detection_s: Optional[float]
    matched_episode: Optional[AlertEpisode]


@dataclass
class DetectorMetrics:
    detector: str
    threshold: float
    threshold_source: str
    detected_events: int
    total_events: int
    recall: float
    recall_by_fault_type: Dict[str, float]
    missed_events: int
    missed_by_fault_type: Dict[str, int]
    false_alert_episodes: int
    clean_operating_hours: float
    false_alerts_per_clean_hour: float
    median_time_to_detection_s: Optional[float]
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def episodes_from_scores(
    run_id: str,
    scores: Sequence[float],
    threshold: float,
) -> List[AlertEpisode]:
    """Merge consecutive alerting samples into episodes."""
    episodes: List[AlertEpisode] = []
    start: Optional[int] = None
    for index, score in enumerate(scores):
        alerting = score > threshold
        if alerting and start is None:
            start = index
        elif not alerting and start is not None:
            episodes.append(AlertEpisode(run_id, start, index - 1))
            start = None
    if start is not None:
        episodes.append(AlertEpisode(run_id, start, len(scores) - 1))
    return episodes


def match_events(
    run: SensorRun,
    episodes: Sequence[AlertEpisode],
) -> List[MatchResult]:
    """Match labeled fault events to alert episodes under the documented rules."""
    if run.is_clean or run.fault is None:
        return []

    fault = run.fault
    event_interval = (fault.start_idx, fault.end_idx)
    candidates = [
        ep
        for ep in episodes
        if _overlaps(event_interval, (ep.start_idx, ep.end_idx))
    ]
    candidates.sort(key=lambda ep: (ep.start_idx, ep.end_idx))

    if not candidates:
        return [
            MatchResult(
                event_run_id=run.run_id,
                fault_type=fault.fault_type,
                channel=fault.channel,
                detected=False,
                time_to_detection_s=None,
                matched_episode=None,
            )
        ]

    chosen = candidates[0]
    delay_samples = max(0, chosen.start_idx - fault.start_idx)
    delay_s = delay_samples * run.sampling_interval_s
    return [
        MatchResult(
            event_run_id=run.run_id,
            fault_type=fault.fault_type,
            channel=fault.channel,
            detected=True,
            time_to_detection_s=delay_s,
            matched_episode=chosen,
        )
    ]


def select_threshold(
    detector: DetectorAdapter,
    dataset: BenchmarkDataset,
    config: BenchmarkConfig = DEFAULT_CONFIG,
) -> Tuple[float, str, List[str]]:
    """Choose a validation threshold under the false-alert budget.

    Returns:
        Tuple of (threshold, source_label, notes).
    """
    val_clean = dataset.clean_runs_in("val")
    val_fault = dataset.fault_runs_in("val")
    clean_scores = {run.run_id: detector.score_run(run) for run in val_clean}
    fault_scores = {run.run_id: detector.score_run(run) for run in val_fault}

    grid = _threshold_grid(clean_scores, fault_scores)
    budget = config.false_alert_budget_per_clean_hour
    notes: List[str] = []

    best: Optional[Tuple[float, float, float]] = None  # (recall, -fa_rate, threshold)
    fallback: Optional[Tuple[float, float]] = None  # (fa_rate, threshold) minimize fa

    for threshold in grid:
        metrics = _evaluate_partition(
            detector_name=detector.name,
            threshold=threshold,
            clean_runs=val_clean,
            fault_runs=val_fault,
            score_lookup={**clean_scores, **fault_scores},
            threshold_source="validation_candidate",
        )
        fa_rate = metrics.false_alerts_per_clean_hour
        if fallback is None or fa_rate < fallback[0] or (
            math.isclose(fa_rate, fallback[0]) and threshold > fallback[1]
        ):
            fallback = (fa_rate, threshold)

        if fa_rate <= budget + 1e-12:
            key = (metrics.recall, -fa_rate, threshold)
            if best is None or key > (best[0], best[1], best[2]):
                best = (metrics.recall, -fa_rate, threshold)

    if best is not None:
        return best[2], "validation_budget", notes

    assert fallback is not None
    notes.append(
        "No threshold met the false-alert budget on validation; "
        "using the most conservative grid value (lowest false-alert rate)."
    )
    return fallback[1], "validation_fallback_conservative", notes


def evaluate_detector(
    detector: DetectorAdapter,
    dataset: BenchmarkDataset,
    threshold: float,
    threshold_source: str,
    partition: str,
    notes: Optional[List[str]] = None,
) -> DetectorMetrics:
    """Evaluate a fitted detector on one partition with a frozen threshold."""
    clean_runs = dataset.clean_runs_in(partition)
    fault_runs = dataset.fault_runs_in(partition)
    score_lookup = {
        run.run_id: detector.score_run(run) for run in list(clean_runs) + list(fault_runs)
    }
    metrics = _evaluate_partition(
        detector_name=detector.name,
        threshold=threshold,
        clean_runs=clean_runs,
        fault_runs=fault_runs,
        score_lookup=score_lookup,
        threshold_source=threshold_source,
    )
    if notes:
        metrics.notes.extend(notes)
    return metrics


def _evaluate_partition(
    detector_name: str,
    threshold: float,
    clean_runs: Sequence[SensorRun],
    fault_runs: Sequence[SensorRun],
    score_lookup: Dict[str, List[float]],
    threshold_source: str,
) -> DetectorMetrics:
    false_episodes = 0
    clean_hours = 0.0
    for run in clean_runs:
        scores = score_lookup[run.run_id]
        false_episodes += len(episodes_from_scores(run.run_id, scores, threshold))
        clean_hours += run.duration_hours

    matches: List[MatchResult] = []
    # Track episodes already used so a stuck-on alarm cannot claim every event.
    used_episodes: set = set()
    for run in fault_runs:
        scores = score_lookup[run.run_id]
        episodes = episodes_from_scores(run.run_id, scores, threshold)
        # Filter out episodes already consumed in this run by prior matching.
        # With one event per fault run in this generator, this mainly documents
        # the permanent-alarm rule for multi-event extensions.
        available = [
            ep
            for ep in episodes
            if (ep.run_id, ep.start_idx, ep.end_idx) not in used_episodes
        ]
        results = match_events(run, available)
        for result in results:
            if result.detected and result.matched_episode is not None:
                ep = result.matched_episode
                used_episodes.add((ep.run_id, ep.start_idx, ep.end_idx))
        matches.extend(results)

    total = len(matches)
    detected = sum(1 for m in matches if m.detected)
    missed = total - detected

    by_type_total: Dict[str, int] = {}
    by_type_hit: Dict[str, int] = {}
    for match in matches:
        by_type_total[match.fault_type] = by_type_total.get(match.fault_type, 0) + 1
        if match.detected:
            by_type_hit[match.fault_type] = by_type_hit.get(match.fault_type, 0) + 1

    recall_by_type = {
        fault_type: (
            by_type_hit.get(fault_type, 0) / by_type_total[fault_type]
            if by_type_total[fault_type]
            else 0.0
        )
        for fault_type in sorted(by_type_total)
    }
    missed_by_type = {
        fault_type: by_type_total[fault_type] - by_type_hit.get(fault_type, 0)
        for fault_type in sorted(by_type_total)
    }

    delays = [
        m.time_to_detection_s
        for m in matches
        if m.detected and m.time_to_detection_s is not None
    ]
    median_ttd = _median(delays) if delays else None
    fa_rate = (false_episodes / clean_hours) if clean_hours > 0 else float("inf")

    return DetectorMetrics(
        detector=detector_name,
        threshold=threshold,
        threshold_source=threshold_source,
        detected_events=detected,
        total_events=total,
        recall=(detected / total) if total else 0.0,
        recall_by_fault_type=recall_by_type,
        missed_events=missed,
        missed_by_fault_type=missed_by_type,
        false_alert_episodes=false_episodes,
        clean_operating_hours=clean_hours,
        false_alerts_per_clean_hour=fa_rate,
        median_time_to_detection_s=median_ttd,
    )


def _overlaps(a: Tuple[int, int], b: Tuple[int, int]) -> bool:
    return a[0] <= b[1] and b[0] <= a[1]


def _median(values: Sequence[float]) -> float:
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2 == 1:
        return float(ordered[mid])
    return float(0.5 * (ordered[mid - 1] + ordered[mid]))


def score_threshold_grid(
    clean_scores: Dict[str, List[float]],
    fault_scores: Dict[str, List[float]],
) -> List[float]:
    """Return the descending score grid used to select MAD thresholds."""
    return _threshold_grid(clean_scores, fault_scores)


def _threshold_grid(
    clean_scores: Dict[str, List[float]],
    fault_scores: Dict[str, List[float]],
) -> List[float]:
    """Build a descending grid spanning observed scores."""
    values: List[float] = []
    for scores in list(clean_scores.values()) + list(fault_scores.values()):
        values.extend(scores)
    if not values:
        return [0.0]
    lo = min(values)
    hi = max(values)
    if math.isclose(lo, hi):
        return [hi]
    # Dense enough for Isolation Forest continuous scores and MAD z-scores.
    steps = 40
    grid = [hi - (hi - lo) * i / steps for i in range(steps + 1)]
    # Always include a very high threshold (almost never alerts).
    grid.append(hi + abs(hi) + 1.0)
    return sorted(set(round(value, 10) for value in grid), reverse=True)
