#!/usr/bin/env python3
"""Rollout horizon extension: recursive error growth at 1h/2h/4h.

Step = 10 minutes, so horizons 6/12/24 steps = 1h/2h/4h.
Uses saved LSTM weights; ridge refit in-script; seasonal naive reference.
Starts every 6 steps over the test period for all horizons (same starts
where possible) so curves are comparable.
"""
import json, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from common import (ROOT, LSTM, load_data, ridge_weights,
                    rollout_recurrent, rollout_ridge, rollout_seasonal)

def main():
    S, Z, mu, sd = load_data()
    lstm = LSTM.load(os.path.join(ROOT, "results", "lstm_weights.npz"))
    W = ridge_weights(Z)
    horizons = [6, 12, 24]
    res = {"step_minutes": 10,
           "horizons": {f"{h}_steps_{h//6}h": {
               "lstm": rollout_recurrent(lstm, S, Z, mu, sd, h, stride=6),
               "ridge": rollout_ridge(W, S, Z, mu, sd, h, stride=6),
               "seasonal_naive": rollout_seasonal(S, h, stride=6)}
               for h in horizons}}
    for h in horizons:
        d = res["horizons"][f"{h}_steps_{h//6}h"]
        d["lstm_vs_ridge_pct"] = round(100 * (1 - d["lstm"] / d["ridge"]), 2)
        d["lstm_vs_seasonal_pct"] = round(100 * (1 - d["lstm"] / d["seasonal_naive"]), 2)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    json.dump(res, open(os.path.join(ROOT, "results", "rollout_horizon.json"), "w"), indent=2)
    x = [h // 6 for h in horizons]
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    for key, label, color in [("lstm", "LSTM rollout", "#c2185b"),
                              ("ridge", "ridge rollout", "#f2a541"),
                              ("seasonal_naive", "seasonal naive", "#999999")]:
        y = [res["horizons"][f"{h}_steps_{h//6}h"][key] for h in horizons]
        ax.plot(x, y, marker="o", label=label, color=color, lw=1.8)
        for xi, yi in zip(x, y):
            ax.text(xi, yi + 3, f"{yi:.1f}", ha="center", fontsize=9)
    ax.set_xlabel("rollout horizon (hours, recursive, 10-min steps)")
    ax.set_ylabel("MAE (lower is better)")
    ax.set_xticks(x); ax.legend(fontsize=9)
    ax.set_title("Rollout error growth: 1h / 2h / 4h, top-100 Milan cells")
    plt.tight_layout()
    plt.savefig(os.path.join(ROOT, "figures", "rollout_horizon.png"), dpi=160)
    print("saved results/rollout_horizon.json, figures/rollout_horizon.png")

if __name__ == "__main__":
    main()
