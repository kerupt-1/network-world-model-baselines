#!/usr/bin/env python3
"""Robustness: Gaussian noise on observed inputs, 1-step MAE degradation.

Noise sigma is in z-score units, added to the two traffic channels of the
LSTM input window only (time-of-day channels untouched, targets clean).
Saved LSTM weights, full test set, fixed seed, 3 noise draws averaged.
"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from common import ROOT, LSTM, TRAIN_END, load_data, make_windows, predict_batched

def main():
    S, Z, mu, sd = load_data()
    lstm = LSTM.load(os.path.join(ROOT, "results", "lstm_weights.npz"))
    Xte, yte, cell = make_windows(Z, list(range(TRAIN_END, S.shape[0])))
    truth = yte * sd[cell] + mu[cell]
    rng = np.random.default_rng(7)
    sigmas = [0.0, 0.1, 0.25, 0.5, 1.0]
    res = {"noise": "gaussian on input traffic channels, sigma in z units",
           "draws_averaged": 3, "mae_1step_by_sigma": {}}
    for sigma in sigmas:
        maes = []
        for _ in range(3 if sigma > 0 else 1):
            X = Xte.copy()
            if sigma > 0:
                X[:, :, :2] += rng.normal(0, sigma, X[:, :, :2].shape)
            pred = predict_batched(lstm, X) * sd[cell] + mu[cell]
            maes.append(float(np.mean(np.abs(pred - truth))))
        res["mae_1step_by_sigma"][str(sigma)] = {
            "mae": float(np.mean(maes)), "std_across_draws": float(np.std(maes))}
    base = res["mae_1step_by_sigma"]["0.0"]["mae"]
    for sigma in sigmas:
        d = res["mae_1step_by_sigma"][str(sigma)]
        d["degradation_pct_vs_clean"] = round(100 * (d["mae"] / base - 1), 2)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    json.dump(res, open(os.path.join(ROOT, "results", "robustness_noise.json"), "w"), indent=2)
    y = [res["mae_1step_by_sigma"][str(s)]["mae"] for s in sigmas]
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.plot(sigmas, y, marker="o", color="#7b2bbb", lw=1.8)
    for xi, yi in zip(sigmas, y):
        ax.text(xi, yi + 1.5, f"{yi:.1f}", ha="center", fontsize=9)
    ax.set_xlabel("input noise sigma (z-score units)")
    ax.set_ylabel("1-step MAE (lower is better)")
    ax.set_title("LSTM robustness to observation noise, top-100 Milan cells")
    plt.tight_layout()
    plt.savefig(os.path.join(ROOT, "figures", "robustness_noise.png"), dpi=160)
    print("saved results/robustness_noise.json, figures/robustness_noise.png")

if __name__ == "__main__":
    main()
