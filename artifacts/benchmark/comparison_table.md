# SIMULATION-BASED detector comparison (held-out test)

- Dataset seed: `42`
- Independent source runs: `36`
- Split sizes (source runs): train/val/test ≈ 50%/25%/25%
- False-alert budget (validation): `2.0` episodes / clean hour
- Corpus summary: `{"train": {"total_runs": 90, "clean_runs": 18, "fault_runs": 72, "source_runs": 18}, "val": {"total_runs": 45, "clean_runs": 9, "fault_runs": 36, "source_runs": 9}, "test": {"total_runs": 45, "clean_runs": 9, "fault_runs": 36, "source_runs": 9}}`

| Detector | Detected events | Recall | FA / clean hour | Clean hours | Missed | Median TTD (s) |
|----------|-----------------|--------|-----------------|-------------|--------|----------------|
| `mad` | 13/36 | 0.361 | 1.111 | 0.9000 | 23 | 0.0 |
| `iforest_raw` | 13/36 | 0.361 | 13.333 | 0.9000 | 23 | 2.0 |
| `iforest_temporal` | 0/36 | 0.000 | 0.000 | 0.9000 | 36 | n/a |

Recall by fault type:
- `mad`: bias_drift=0.222, sensor_freeze=0.333, spike=0.556
- `iforest_raw`: bias_drift=0.222, sensor_freeze=0.389, spike=0.444
- `iforest_temporal`: bias_drift=0.000, sensor_freeze=0.000, spike=0.000
