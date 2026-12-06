"""Offline fault-detection benchmark (simulation-based).

This package is intentionally separate from the Azure Functions runtime.
It depends on scikit-learn and matplotlib via ``requirements-benchmark.txt``.
All generated data and metrics are labeled as simulation results.
"""

from .config import DEFAULT_BENCHMARK_SEED, DEFAULT_CONFIG

__all__ = ["DEFAULT_BENCHMARK_SEED", "DEFAULT_CONFIG"]
