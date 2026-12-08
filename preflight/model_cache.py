"""Versioned, thread-safe cache for the MAD detector used by the Azure API.

Ordinary warm POST requests reuse a fitted :class:`RobustAnomalyDetector`
loaded from ``airplane_data.csv`` (or ``TRAINING_DATA_PATH``). The cache
refreshes when the resolved training path or the file mtime/size fingerprint
changes. Concurrent callers never observe a partially initialized model:
a temporary holds the new detector until it is fully fitted, then the
reference is swapped under a lock.

Refresh policy:
* First successful load builds the detector and stores the fingerprint.
* Later requests reuse the cached instance when the fingerprint matches.
* If the training file changes (or ``TRAINING_DATA_PATH`` points elsewhere),
  the next request rebuilds the detector.
* Load/fit failures raise :class:`~preflight.errors.TrainingDataError` and
  leave any previously successful cache intact.
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Optional, Tuple

from .anomaly_model import RobustAnomalyDetector
from .config import REQUIRED_FEATURES
from .data_repository import load_training_samples
from .errors import TrainingDataError

_LOGGER = logging.getLogger(__name__)

_LOCK = threading.Lock()
_CACHED_DETECTOR: Optional[RobustAnomalyDetector] = None
_CACHED_FINGERPRINT: Optional[Tuple[str, int, int]] = None
_ARTIFACT_VERSION: str = "mad-v1"


def artifact_version() -> str:
    """Return the version string for the cached MAD artifact."""
    return _ARTIFACT_VERSION


def _fingerprint(csv_path: Path) -> Tuple[str, int, int]:
    """Return a content fingerprint for the training CSV on disk."""
    if not csv_path.exists():
        raise TrainingDataError(f"Training data file not found: {csv_path.name}")
    stats = csv_path.stat()
    return (str(csv_path.resolve()), int(stats.st_mtime_ns), int(stats.st_size))


def get_detector(csv_path: Path) -> RobustAnomalyDetector:
    """Return a fitted MAD detector for ``csv_path``, reusing a warm cache.

    Args:
        csv_path: Path to the training CSV (typically from
            :func:`preflight.config.training_data_path`).

    Returns:
        RobustAnomalyDetector: A fitted detector ready for classification.

    Raises:
        TrainingDataError: If the CSV is missing or contains no valid rows.
    """
    assert isinstance(csv_path, Path), "csv_path must be a Path"
    fingerprint = _fingerprint(csv_path)

    with _LOCK:
        global _CACHED_DETECTOR, _CACHED_FINGERPRINT
        if (
            _CACHED_DETECTOR is not None
            and _CACHED_FINGERPRINT == fingerprint
        ):
            return _CACHED_DETECTOR

    # Fit outside the lock so concurrent readers keep using the previous
    # complete instance while a refresh is in progress.
    samples = load_training_samples(csv_path)
    detector = RobustAnomalyDetector(REQUIRED_FEATURES).fit(samples)

    with _LOCK:
        # Re-check: another thread may have finished the same refresh.
        if (
            _CACHED_DETECTOR is not None
            and _CACHED_FINGERPRINT == fingerprint
        ):
            return _CACHED_DETECTOR
        _CACHED_DETECTOR = detector
        _CACHED_FINGERPRINT = fingerprint
        _LOGGER.info(
            "Cached MAD detector %s from %s (%d samples)",
            _ARTIFACT_VERSION,
            csv_path.name,
            len(samples),
        )
        return _CACHED_DETECTOR


def clear_cache() -> None:
    """Drop the cached detector. Intended for tests and local measurement."""
    global _CACHED_DETECTOR, _CACHED_FINGERPRINT
    with _LOCK:
        _CACHED_DETECTOR = None
        _CACHED_FINGERPRINT = None


def cache_info() -> dict:
    """Return a snapshot of cache state for diagnostics and benchmarks."""
    with _LOCK:
        return {
            "artifact_version": _ARTIFACT_VERSION,
            "is_warm": _CACHED_DETECTOR is not None,
            "fingerprint": _CACHED_FINGERPRINT,
        }
