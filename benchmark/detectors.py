"""Benchmark detector adapters sharing a common scoring interface.

A. Median/MAD (existing API model) with continuous max-scaled-deviation score.
B. Isolation Forest on the four raw channels.
C. Isolation Forest on raw channels plus causal temporal features.

Both Isolation Forest configurations share hyperparameters so the experiment
isolates the contribution of temporal features.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List, Optional, Sequence

from preflight.anomaly_model import RobustAnomalyDetector
from preflight.config import DEFAULT_MAD_THRESHOLD, REQUIRED_FEATURES

from .config import BenchmarkConfig, DEFAULT_CONFIG
from .features import CausalFeatureState
from .generate import SensorRun, rows_from_runs


class DetectorAdapter(ABC):
    """Common interface: fit on nominal train runs, score ordered runs."""

    name: str

    @abstractmethod
    def fit(self, train_runs: Sequence[SensorRun]) -> None:
        """Fit using nominal (clean) training runs only."""

    @abstractmethod
    def score_run(self, run: SensorRun) -> List[float]:
        """Return a higher-is-more-anomalous score per sample (causal order)."""


class MadDetector(DetectorAdapter):
    """Existing median/MAD detector with continuous anomaly score."""

    name = "mad"

    def __init__(self, mad_threshold: float = DEFAULT_MAD_THRESHOLD) -> None:
        self._mad_threshold = mad_threshold
        self._model: Optional[RobustAnomalyDetector] = None

    @property
    def default_threshold(self) -> float:
        """API-compatible alert threshold on the continuous score."""
        return self._mad_threshold

    def fit(self, train_runs: Sequence[SensorRun]) -> None:
        samples = rows_from_runs(train_runs)
        assert samples, "MAD fit requires nominal training samples"
        self._model = RobustAnomalyDetector(
            REQUIRED_FEATURES,
            mad_threshold=self._mad_threshold,
        ).fit(samples)

    def score_run(self, run: SensorRun) -> List[float]:
        assert self._model is not None, "detector must be fitted"
        return self._model.score_samples([list(row) for row in run.samples])


class IsolationForestRaw(DetectorAdapter):
    """Isolation Forest over the four raw sensor channels."""

    name = "iforest_raw"

    def __init__(self, config: BenchmarkConfig = DEFAULT_CONFIG) -> None:
        self._config = config
        self._model = None

    def fit(self, train_runs: Sequence[SensorRun]) -> None:
        from sklearn.ensemble import IsolationForest

        samples = rows_from_runs(train_runs)
        assert samples, "IsolationForest fit requires nominal training samples"
        model = IsolationForest(
            n_estimators=self._config.iforest_estimators,
            contamination=self._config.iforest_contamination,
            random_state=self._config.iforest_random_state,
            n_jobs=1,
        )
        model.fit(samples)
        self._model = model

    def score_run(self, run: SensorRun) -> List[float]:
        assert self._model is not None, "detector must be fitted"
        # decision_function: higher = more normal; invert for anomaly score.
        raw = self._model.decision_function(run.samples)
        return [float(-value) for value in raw]


class IsolationForestTemporal(DetectorAdapter):
    """Isolation Forest over raw channels plus causal temporal features."""

    name = "iforest_temporal"

    def __init__(self, config: BenchmarkConfig = DEFAULT_CONFIG) -> None:
        self._config = config
        self._model = None
        self._feature_state = CausalFeatureState(config)

    def fit(self, train_runs: Sequence[SensorRun]) -> None:
        from sklearn.ensemble import IsolationForest

        assert train_runs, "IsolationForest fit requires nominal training runs"
        feature_rows: List[List[float]] = []
        for run in train_runs:
            feature_rows.extend(self._feature_state.transform_run(run.samples))
        model = IsolationForest(
            n_estimators=self._config.iforest_estimators,
            contamination=self._config.iforest_contamination,
            random_state=self._config.iforest_random_state,
            n_jobs=1,
        )
        model.fit(feature_rows)
        self._model = model

    def score_run(self, run: SensorRun) -> List[float]:
        assert self._model is not None, "detector must be fitted"
        features = self._feature_state.transform_run(run.samples)
        raw = self._model.decision_function(features)
        return [float(-value) for value in raw]


def build_detectors(config: BenchmarkConfig = DEFAULT_CONFIG) -> List[DetectorAdapter]:
    """Return the three release-1 detectors in comparison order."""
    return [
        MadDetector(),
        IsolationForestRaw(config),
        IsolationForestTemporal(config),
    ]
