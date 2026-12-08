"""Causal persistence (freeze) detector for the offline benchmark.

A channel is a freeze candidate while every reading since an anchor stays
within a tolerance of that anchor value. The anchor is the reading at which
the current candidate began. Duration is ``timestamp - anchor_timestamp``,
so slow steps that walk away from the anchor end the candidate even when
each individual step is smaller than the tolerance.

Candidate start
    The first sample of a run, the first sample after an observation gap,
    or the sample that fell outside the previous anchor's tolerance.

Candidate clear
    The next sample is outside ``|x - anchor| <= tolerance``, or the next
    timestamp is more than ``max_gap_s`` after the previous timestamp.
    Clearing starts a new candidate at that sample and drops any alert.

Alert
    The candidate alerts on the first sample whose elapsed time is at least
    ``min_duration_s``, and on later samples until it clears. Only the
    current and earlier readings on this run are used.

State is reset at the start of every run. Fault labels are not inputs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from .config import CHANNELS
from .generate import SensorRun


@dataclass(frozen=True)
class FreezeSettings:
    """Tolerances are in sensor units; duration and gap are in seconds."""

    tolerances: Dict[str, float]
    min_duration_s: float
    max_gap_s: float

    def to_dict(self) -> Dict[str, object]:
        return {
            "tolerances": {name: self.tolerances[name] for name in CHANNELS},
            "min_duration_s": self.min_duration_s,
            "max_gap_s": self.max_gap_s,
            "tolerance_sum": float(sum(self.tolerances[name] for name in CHANNELS)),
        }


@dataclass
class FreezeEpisode:
    """One contiguous per-channel alert. Built from scores, not from labels."""

    channel: str
    start_idx: int
    end_idx: int
    onset_time_s: float
    anchor_value: float


def scan_channel(
    values: Sequence[float],
    timestamps: Sequence[float],
    tolerance: float,
    min_duration_s: float,
    max_gap_s: float,
) -> Tuple[List[bool], List[float]]:
    """Return per-sample alert flags and the anchor value in force.

    ``tolerance`` is inclusive: ``abs(value - anchor) <= tolerance`` stays
    on the current candidate. A gap strictly greater than ``max_gap_s``
    resets the candidate before the new sample is considered.
    """
    assert tolerance >= 0.0, "tolerance must be non-negative"
    assert min_duration_s >= 0.0, "min_duration_s must be non-negative"
    assert max_gap_s > 0.0, "max_gap_s must be positive"
    assert len(values) == len(timestamps), "values and timestamps must align"

    alerting: List[bool] = []
    anchors: List[float] = []
    anchor_value: Optional[float] = None
    anchor_time: Optional[float] = None
    last_time: Optional[float] = None

    for value, timestamp in zip(values, timestamps):
        sample = float(value)
        time_s = float(timestamp)
        gap = last_time is not None and (time_s - last_time) > max_gap_s
        outside = (
            anchor_value is not None
            and abs(sample - anchor_value) > tolerance
        )
        if anchor_value is None or gap or outside:
            anchor_value = sample
            anchor_time = time_s
            last_time = time_s
            alerting.append(False)
            anchors.append(anchor_value)
            continue

        assert anchor_time is not None
        last_time = time_s
        elapsed = time_s - anchor_time
        alerting.append(elapsed >= min_duration_s)
        anchors.append(anchor_value)

    assert len(alerting) == len(values), "scan dropped samples"
    return alerting, anchors


class FreezeDetector:
    """Per-channel persistence detector. ``score_run`` resets all state."""

    name = "freeze"

    def __init__(self, settings: FreezeSettings) -> None:
        self.settings = settings
        self._channels: Tuple[str, ...] = CHANNELS
        self._last_run_id: Optional[str] = None

    def reset(self) -> None:
        """Drop any run-local bookkeeping. Channel scans themselves are stateless."""
        self._last_run_id = None

    def score_run(self, run: SensorRun) -> List[float]:
        """Score one ordered run. Future samples cannot affect earlier scores.

        The detector reads ``samples`` and ``timestamps_s`` only.
        """
        self.reset()
        masks = self.channel_masks(run)
        scores = [
            1.0 if any(masks[name][index] for name in self._channels) else 0.0
            for index in range(run.n_samples)
        ]
        self._last_run_id = run.run_id
        assert len(scores) == run.n_samples, "score length mismatch"
        return scores

    def channel_masks(self, run: SensorRun) -> Dict[str, List[bool]]:
        """Alert flags per channel, using only samples and timestamps."""
        masks: Dict[str, List[bool]] = {}
        for index, name in enumerate(self._channels):
            values = [row[index] for row in run.samples]
            flags, _anchors = scan_channel(
                values,
                run.timestamps_s,
                self.settings.tolerances[name],
                self.settings.min_duration_s,
                self.settings.max_gap_s,
            )
            masks[name] = flags
        return masks

    def channel_trace(
        self,
        run: SensorRun,
        channel: str,
    ) -> Tuple[List[bool], List[float]]:
        """Alert flags and anchor values for one channel."""
        index = self._channels.index(channel)
        values = [row[index] for row in run.samples]
        return scan_channel(
            values,
            run.timestamps_s,
            self.settings.tolerances[channel],
            self.settings.min_duration_s,
            self.settings.max_gap_s,
        )

    def channel_episodes(self, run: SensorRun) -> List[FreezeEpisode]:
        """Contiguous per-channel alerts with onset time and anchor."""
        episodes: List[FreezeEpisode] = []
        for name in self._channels:
            flags, anchors = self.channel_trace(run, name)
            start: Optional[int] = None
            for index, flag in enumerate(flags):
                if flag and start is None:
                    start = index
                elif not flag and start is not None:
                    episodes.append(
                        _episode(run, name, start, index - 1, anchors[start])
                    )
                    start = None
            if start is not None:
                episodes.append(
                    _episode(run, name, start, len(flags) - 1, anchors[start])
                )
        return episodes


def or_alert_scores(
    mad_scores: Sequence[float],
    mad_threshold: float,
    freeze_scores: Sequence[float],
) -> List[float]:
    """Combine MAD and freeze alerts into one sample score.

    A sample alerts when the MAD score is strictly above ``mad_threshold``
    or the freeze score is strictly above 0. Overlapping alerts stay one
    episode when the caller merges consecutive scores.
    """
    assert len(mad_scores) == len(freeze_scores), "score lengths must match"
    combined: List[float] = []
    for mad_score, freeze_score in zip(mad_scores, freeze_scores):
        if mad_score > mad_threshold or freeze_score > 0.0:
            combined.append(1.0)
        else:
            combined.append(0.0)
    return combined


def earliest_new_same_channel_alert(
    episodes: Sequence[FreezeEpisode],
    channel: str,
    onset_idx: int,
    end_idx: int,
    sampling_interval_s: float,
) -> Optional[float]:
    """Return the delay of the earliest new persistence alert on ``channel``.

    The episode must start at or after ``onset_idx`` and at or before
    ``end_idx``. An episode that is already active at onset does not qualify
    unless its start index is exactly ``onset_idx``. Delay is
    ``(start_idx - onset_idx) * sampling_interval_s``.
    """
    assert sampling_interval_s > 0.0, "sampling interval must be positive"
    assert onset_idx <= end_idx, "onset must not follow the event end"
    started = [
        episode
        for episode in episodes
        if episode.channel == channel and onset_idx <= episode.start_idx <= end_idx
    ]
    if not started:
        return None
    earliest = min(started, key=lambda episode: (episode.start_idx, episode.end_idx))
    return (earliest.start_idx - onset_idx) * sampling_interval_s


def count_true_runs(flags: Sequence[bool]) -> int:
    """Count contiguous True runs. Matches episode merging at threshold 0."""
    count = 0
    active = False
    for flag in flags:
        if flag and not active:
            count += 1
            active = True
        elif not flag:
            active = False
    return count


def _episode(
    run: SensorRun,
    channel: str,
    start: int,
    end: int,
    anchor: float,
) -> FreezeEpisode:
    return FreezeEpisode(
        channel=channel,
        start_idx=start,
        end_idx=end,
        onset_time_s=float(run.timestamps_s[start]),
        anchor_value=float(anchor),
    )
