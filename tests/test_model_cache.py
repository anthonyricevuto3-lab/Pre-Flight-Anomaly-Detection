"""Verification tests for the warm MAD model cache."""

from pathlib import Path

from preflight import model_cache, service


_CSV = (
    "timestamp,rpm,temperature,pressure,voltage\n"
    "1,1500,75.0,3000.0,28.0\n"
    "2,1510,75.5,3010.0,28.1\n"
    "3,1490,74.5,2990.0,27.9\n"
    "4,1505,75.2,3005.0,28.0\n"
)


def _write_csv(tmp_path: Path) -> Path:
    path = tmp_path / "airplane_data.csv"
    path.write_text(_CSV, encoding="utf-8")
    return path


def test_warm_inference_reuses_cached_detector(tmp_path):
    path = _write_csv(tmp_path)
    model_cache.clear_cache()
    first = model_cache.get_detector(path)
    second = model_cache.get_detector(path)
    assert first is second
    assert model_cache.cache_info()["is_warm"] is True


def test_cache_refreshes_when_training_file_changes(tmp_path):
    path = _write_csv(tmp_path)
    model_cache.clear_cache()
    first = model_cache.get_detector(path)
    path.write_text(
        _CSV + "5,1502,75.1,3001.0,28.0\n",
        encoding="utf-8",
    )
    second = model_cache.get_detector(path)
    assert first is not second


def test_detect_readings_rejects_non_finite(tmp_path):
    path = _write_csv(tmp_path)
    model_cache.clear_cache()
    readings = [
        {"rpm": float("nan"), "temperature": 75.0, "pressure": 3000.0, "voltage": 28.0},
        {"rpm": 1500, "temperature": 75.0, "pressure": 3000.0, "voltage": 28.0},
    ]
    report = service.detect_readings(readings, path)
    assert report["total_readings_analyzed"] == 1
