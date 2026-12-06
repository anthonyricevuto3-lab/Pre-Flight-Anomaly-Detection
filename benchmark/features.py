"""Causal time-series features for the temporal Isolation Forest.

Features use only past and present samples within a single run. State is
reset between runs. Changing a future reading cannot affect earlier scores.

Warm-up: for trailing window ``W``, the first ``W - 1`` samples use whatever
history is available (partial windows). Scores are still emitted for those
samples so evaluation stays aligned with timestamps.
"""

from __future__ import annotations

from collections import deque
from typing import Deque, Dict, List, Sequence, Tuple

from .config import CHANNELS, MEANINGFUL_CHANGE, BenchmarkConfig, DEFAULT_CONFIG


def temporal_feature_names(channels: Sequence[str] = CHANNELS) -> Tuple[str, ...]:
    """Return ordered feature names: raw channels then per-channel temporals."""
    names: List[str] = list(channels)
    for channel in channels:
        names.append(f"{channel}_trailing_std")
        names.append(f"{channel}_slope")
        names.append(f"{channel}_time_since_change")
    return tuple(names)


class CausalFeatureState:
    """Per-run causal feature accumulator (reset between runs)."""

    def __init__(self, config: BenchmarkConfig = DEFAULT_CONFIG) -> None:
        self._channels = list(config.channels)
        self._window = config.trailing_window
        self._slope_window = config.slope_window
        self._meaningful = dict(config.meaningful_change)
        self._dt = config.sampling_interval_s
        self._histories: Dict[str, Deque[float]] = {
            name: deque(maxlen=self._window) for name in self._channels
        }
        self._last_change_index: Dict[str, int] = {name: 0 for name in self._channels}
        self._index = 0

    def reset(self) -> None:
        """Clear all run-local state."""
        for history in self._histories.values():
            history.clear()
        self._last_change_index = {name: 0 for name in self._channels}
        self._index = 0

    def transform_row(self, row: Sequence[float]) -> List[float]:
        """Append one sample and return the causal feature vector.

        Args:
            row: Raw channel values in configured channel order.

        Returns:
            List[float]: Raw values plus trailing std, slope, and
            time-since-meaningful-change per channel.
        """
        assert len(row) == len(self._channels), "row length mismatch"
        features: List[float] = [float(value) for value in row]

        for idx, channel in enumerate(self._channels):
            value = float(row[idx])
            history = self._histories[channel]
            prev = history[-1] if history else value
            if abs(value - prev) >= self._meaningful.get(channel, MEANINGFUL_CHANGE[channel]):
                self._last_change_index[channel] = self._index

            history.append(value)
            features.append(_trailing_std(history))
            features.append(_slope(history, self._slope_window, self._dt))
            samples_since = self._index - self._last_change_index[channel]
            features.append(float(samples_since * self._dt))

        self._index += 1
        return features

    def transform_run(self, samples: Sequence[Sequence[float]]) -> List[List[float]]:
        """Transform an ordered run, resetting state first."""
        self.reset()
        return [self.transform_row(row) for row in samples]


def transform_runs(
    runs_samples: Sequence[Sequence[Sequence[float]]],
    config: BenchmarkConfig = DEFAULT_CONFIG,
) -> List[List[float]]:
    """Transform many runs with a reset between each run."""
    state = CausalFeatureState(config)
    rows: List[List[float]] = []
    for samples in runs_samples:
        rows.extend(state.transform_run(samples))
    return rows


def _trailing_std(history: Sequence[float]) -> float:
    if len(history) < 2:
        return 0.0
    mean = sum(history) / len(history)
    var = sum((value - mean) ** 2 for value in history) / len(history)
    return var ** 0.5


def _slope(history: Sequence[float], slope_window: int, dt: float) -> float:
    if len(history) < 2 or dt <= 0.0:
        return 0.0
    window = list(history)[-slope_window:]
    if len(window) < 2:
        return 0.0
    # Simple end-point slope over the available window.
    return (window[-1] - window[0]) / ((len(window) - 1) * dt)
