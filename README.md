# Network World-Model Baselines

Minimal, CPU-only, fully reproducible baselines for learning network state
dynamics: given a grid cell's traffic history, predict its next state and
roll the model forward recursively (the action-free core of world-model
style modelling for networks, cf. MobiWM, arXiv:2604.08199).

## Data

Telecom Italia Milan mobile traffic (Nov 2013), O-RAN SC parsed mirror,
10-minute slots. 14 days (2013-11-01..14), top-100 grid cells by
train-period mean internet traffic. Train: Nov 1-10. Test: Nov 11-14.
`data/milan_top100.npz` (1.5 MB) holds the extracted matrix `S` of shape
(2016, 100); raw daily files are available from the O-RAN SC dataset
repository (`sms-call-internet-mi-2013-11-DD_parsed.tar.gz`).

## Method

All models share the same split and metrics (MAE on raw traffic scale).
Recurrent models are shared across cells with per-cell z-normalisation;
input per step is `[z_s, z_{s-143}, sin/cos time-of-day]`, sequence
length 24 (4 hours), hidden size 32, 8 epochs, pure numpy (hand-written
BPTT + Adam, gradient-checked). Ridge is per-cell on lags
[1, 2, 3, 6, 12, 144] + time-of-day.

## Results (MAE, lower is better)

| Model | 1-step (10 min) | 1h rollout (6 steps) |
|---|---|---|
| Persistence | 87.4 | 119.4 |
| Seasonal naive | 173.9 | 174.3 |
| Ridge | 78.1 | 98.5 |
| Ridge + spatial neighbours | 77.3 | 96.3 |
| LSTM | 77.3 | 89.8 |
| LSTM + spatial neighbours | 77.1 | 91.4 |
| GRU | **76.6** | 92.1 |

Rollout horizon extension (recursive, 10-min steps):

| Horizon | LSTM | Ridge | Seasonal naive |
|---|---|---|---|
| 1h (6 steps) | 89.8 | 98.5 | 174.3 |
| 2h (12 steps) | 99.3 | 116.7 | 174.2 |
| 4h (24 steps) | 111.4 | 142.6 | 174.2 |

Robustness (Gaussian noise on LSTM input traffic channels, sigma in
z-score units, 1-step MAE): clean 77.3; sigma=0.1 → 80.2 (+3.7%);
0.25 → 90.5 (+17.0%); 0.5 → 114.9 (+48.6%); 1.0 → 166.6 (+115.4%).

Findings: (1) the world model's value is rollout stability, not 1-step
accuracy — LSTM's advantage over ridge grows from 0.9% (1-step) to 8.8%
(1h), 15.0% (2h) and 21.9% (4h); (2) spatial neighbours help 1-step
prediction but hurt rollout, because neighbour inputs are themselves
predictions and errors feed each other; (3) GRU wins 1-step but loses
rollout to LSTM; (4) the model is sensitive to observation noise beyond
sigma≈0.25 z-units.

## Reproduce

Requires Python 3.12 + numpy + matplotlib. Each script writes its result
JSON to `results/` and figure to `figures/`:

```bash
python3 scripts/ridge_and_lstm_baselines.py   # ridge + LSTM, saves LSTM weights
python3 scripts/gru_baseline.py               # GRU baseline
python3 scripts/rollout_horizon.py            # 1h/2h/4h rollout curves
python3 scripts/robustness_noise.py           # input-noise robustness
```

`results/summary.json` aggregates all numbers above.
