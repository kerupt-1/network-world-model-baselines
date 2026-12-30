#!/usr/bin/env python3
"""Reproduce the original ridge + LSTM baselines (same split/metrics)."""
import json, os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from common import (ROOT, LSTM, TRAIN_END, LAGS, load_data, ridge_weights,
                    train_recurrent, mae_1step_recurrent, rollout_recurrent,
                    rollout_ridge, rollout_seasonal)

def main():
    S, Z, mu, sd = load_data()
    T = S.shape[0]
    W = ridge_weights(Z)
    # ridge 1-step
    errs = []
    for j in range(S.shape[1]):
        z = Z[:, j]
        for t in range(TRAIN_END, T):
            f = [z[t - lag] for lag in LAGS] + [np.sin(2*np.pi*(t % 144)/144),
                                               np.cos(2*np.pi*(t % 144)/144), 1.0]
            errs.append(abs(float(np.dot(W[j], f)) * sd[j] + mu[j] - S[t, j]))
    ridge1 = float(np.mean(errs))
    ridge6 = rollout_ridge(W, S, Z, mu, sd, 6, stride=6)
    pers1 = float(np.mean(np.abs(S[TRAIN_END-1:T-1] - S[TRAIN_END:T])))
    seas1 = float(np.mean(np.abs(S[TRAIN_END-144:T-144] - S[TRAIN_END:T])))
    lstm = train_recurrent(LSTM(rng=np.random.default_rng(42)), Z)
    res = {"mae_1step_10min": {"persistence": pers1, "seasonal_naive": seas1,
                               "ridge": ridge1,
                               "lstm": mae_1step_recurrent(lstm, S, Z, mu, sd)},
           "mae_rollout_1hour": {"seasonal_naive": rollout_seasonal(S, 6, stride=6),
                                 "ridge": ridge6,
                                 "lstm": rollout_recurrent(lstm, S, Z, mu, sd, 6, stride=6)}}
    print(json.dumps(res, indent=2))
    json.dump(res, open(os.path.join(ROOT, "results", "ridge_lstm.json"), "w"), indent=2)
    np.savez(os.path.join(ROOT, "results", "lstm_weights.npz"),
             Wx=lstm.Wx, Wh=lstm.Wh, b=lstm.b, Wy=lstm.Wy, by=lstm.by)

if __name__ == "__main__":
    main()
