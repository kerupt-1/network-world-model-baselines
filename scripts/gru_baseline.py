#!/usr/bin/env python3
"""GRU world-model baseline: same data/split/hyperparameters as LSTM."""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from common import ROOT, GRU, load_data, train_recurrent, mae_1step_recurrent, rollout_recurrent

def main():
    S, Z, mu, sd = load_data()
    model = train_recurrent(GRU(rng=np.random.default_rng(42)), Z)
    mae1 = mae_1step_recurrent(model, S, Z, mu, sd)
    mae6 = rollout_recurrent(model, S, Z, mu, sd, horizon=6, stride=6)
    res = {"model": "shared GRU hidden=32 seq=24 epochs=8 (numpy)",
           "dataset": "Telecom Italia Milan, 2013-11-01..14, top-100 cells",
           "mae_1step_10min": {"ridge": 78.06, "lstm": 77.34, "gru": mae1},
           "mae_rollout_1hour": {"ridge": 98.51, "lstm": 89.82, "gru": mae6},
           "gru_vs_lstm_1step_pct": round(100 * (1 - mae1 / 77.3371), 2),
           "gru_vs_lstm_rollout_pct": round(100 * (1 - mae6 / 89.8164), 2)}
    print(json.dumps(res, indent=2, ensure_ascii=False))
    json.dump(res, open(os.path.join(ROOT, "results", "gru.json"), "w"), indent=2)
    np.savez(os.path.join(ROOT, "results", "gru_weights.npz"),
             Wx=model.Wx, Wh=model.Wh, b=model.b, Wy=model.Wy, by=model.by)
    labels = ["ridge\n1-step", "LSTM\n1-step", "GRU\n1-step",
              "ridge\n1h rollout", "LSTM\n1h rollout", "GRU\n1h rollout"]
    vals = [78.06, 77.34, mae1, 98.51, 89.82, mae6]
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    ax.bar(labels, vals, color=["#2b7bbb", "#7b2bbb", "#2bb673", "#f2a541", "#c2185b", "#00897b"])
    ax.set_ylabel("MAE (lower is better)")
    ax.set_title("GRU vs LSTM vs ridge, top-100 Milan cells, Nov 11-14")
    for i, v in enumerate(vals):
        ax.text(i, v, f"{v:.1f}", ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(ROOT, "figures", "gru.png"), dpi=160)
    print("saved results/gru.json, figures/gru.png")

if __name__ == "__main__":
    main()
