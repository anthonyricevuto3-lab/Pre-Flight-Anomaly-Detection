# SIMULATION-BASED freeze rule (fresh test, seed 20261205)

- Independent source runs: `400` (`fresh_*`, disjoint from `src_*`)
- Split by source run before faults: train/val/test = 200/100/100
- Clean test hours: `10.0000` (one false alert changes the rate by `0.1000`/h)
- Validation false-alert budget: `2.0` episodes / clean hour

| Detector | Spike | Drift | Freeze | FA episodes | Clean h | FA/h | Steady FA | Steady h | Freeze delay (s) | Freezes missed |
|----------|-------|-------|--------|-------------|---------|------|-----------|----------|------------------|----------------|
| `mad` | 41/100 | 24/100 | 0/200 | 0 | 10.0000 | 0.000 | 0 | 8.0067 | n/a | 200 |
| `freeze` | 1/100 | 2/100 | 200/200 | 4 | 10.0000 | 0.400 | 3 | 8.0067 | 19.5 | 0 |
| `combined` | 42/100 | 26/100 | 200/200 | 4 | 10.0000 | 0.400 | 3 | 8.0067 | 19.5 | 0 |

- `freeze` event overlap 200/200; new same-channel persistence 200/200; same-channel delays (s): {'16': 2, '17': 3, '18': 11, '19': 84, '20': 100}
- `combined` event overlap 200/200; new same-channel persistence 200/200; same-channel delays (s): {'16': 2, '17': 3, '18': 11, '19': 84, '20': 100}

Combined minus MAD: 200 additional freezes (median delay 19.5 s), {'spike': 1, 'bias_drift': 2, 'sensor_freeze': 200}, false-alert episodes +4.
