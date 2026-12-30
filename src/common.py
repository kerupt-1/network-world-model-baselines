"""Shared utilities: Milan traffic data, windows, ridge and recurrent models.

Data: Telecom Italia Milan (Nov 2013), 10-min slots, top-100 grid cells by
train-period mean traffic. 14 days total: train Nov 1-10, test Nov 11-14.
All models share the same split so MAE numbers are directly comparable.
Only numpy + matplotlib are required. No GPU.
"""
import os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEQ, HID = 24, 32
TRAIN_END = 10 * 144          # 144 ten-minute slots per day
LAGS = [1, 2, 3, 6, 12, 144]


def load_data():
    """Return S (T,100) raw traffic, Z z-scored per cell (train stats), mu, sd."""
    S = np.load(os.path.join(ROOT, "data", "milan_top100.npz"))["S"]
    mu, sd = S[:TRAIN_END].mean(0), S[:TRAIN_END].std(0) + 1e-9
    return S, (S - mu) / sd, mu, sd


def make_windows(Z, targets):
    """Input per step: [z_s, z_{s-143}, sin/cos time-of-day]; predict z_t."""
    T, K = Z.shape
    tod = np.arange(T) % 144
    sin, cos = np.sin(2 * np.pi * tod / 144), np.cos(2 * np.pi * tod / 144)
    Xs, ys, cells = [], [], []
    for t in targets:
        steps = np.arange(t - SEQ, t)
        x = np.empty((K, SEQ, 4))
        x[:, :, 0] = Z[steps].T
        x[:, :, 1] = Z[steps - 143].T
        x[:, :, 2] = sin[steps][None, :]
        x[:, :, 3] = cos[steps][None, :]
        Xs.append(x); ys.append(Z[t]); cells.append(np.arange(K))
    return np.concatenate(Xs), np.concatenate(ys), np.concatenate(cells)


def window_from_hist(hist, t, K=100):
    """Build (K,SEQ,4) input for predicting step t from hist list of z-rows."""
    steps = np.arange(t - SEQ, t)
    H = np.array(hist)
    tod = steps % 144
    x = np.empty((K, SEQ, 4))
    x[:, :, 0] = H[steps].T
    x[:, :, 1] = H[steps - 143].T
    x[:, :, 2] = np.sin(2 * np.pi * tod / 144)[None, :]
    x[:, :, 3] = np.cos(2 * np.pi * tod / 144)[None, :]
    return x


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -30, 30)))


class _Adam:
    def _init_adam(self):
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]
        self.step = 0

    def adam(self, grads, lr):
        self.step += 1
        norm = np.sqrt(sum((g ** 2).sum() for g in grads))
        if norm > 5.0:
            grads = [g * 5.0 / norm for g in grads]
        for k, (p, g) in enumerate(zip(self.params, grads)):
            self.m[k] = 0.9 * self.m[k] + 0.1 * g
            self.v[k] = 0.999 * self.v[k] + 0.001 * g * g
            mh = self.m[k] / (1 - 0.9 ** self.step)
            vh = self.v[k] / (1 - 0.999 ** self.step)
            p -= lr * mh / (np.sqrt(vh) + 1e-8)


class LSTM(_Adam):
    def __init__(self, din=4, hid=HID, rng=None):
        rng = rng or np.random.default_rng(42)
        self.hid = hid
        s = lambda *sh: rng.normal(0, np.sqrt(1.0 / sh[0]), sh)
        self.Wx, self.Wh = s(din, 4 * hid), s(hid, 4 * hid)
        self.b = np.zeros(4 * hid); self.b[hid:2 * hid] = 1.0
        self.Wy, self.by = s(hid, 1), np.zeros(1)
        self.params = [self.Wx, self.Wh, self.b, self.Wy, self.by]
        self._init_adam()

    @classmethod
    def load(cls, path):
        d = np.load(path); m = cls.__new__(cls)
        m.hid = d["Wh"].shape[0]
        m.Wx, m.Wh, m.b, m.Wy, m.by = d["Wx"], d["Wh"], d["b"], d["Wy"], d["by"]
        m.params = [m.Wx, m.Wh, m.b, m.Wy, m.by]
        m._init_adam()
        return m

    def forward(self, X, train=False):
        B, T, _ = X.shape; H = self.hid
        h = np.zeros((B, H)); c = np.zeros((B, H)); cache = []
        for t in range(T):
            gates = X[:, t] @ self.Wx + h @ self.Wh + self.b
            i, f, o = sigmoid(gates[:, :H]), sigmoid(gates[:, H:2*H]), sigmoid(gates[:, 2*H:3*H])
            g = np.tanh(gates[:, 3*H:])
            c_new = f * c + i * g
            h_new = o * np.tanh(c_new)
            if train:
                cache.append((X[:, t], h, c, i, f, o, g, c_new))
            h, c = h_new, c_new
        return (h @ self.Wy + self.by)[:, 0], (cache, h)

    def backward(self, cache_h, dy):
        cache, h = cache_h; H = self.hid
        grads = [np.zeros_like(p) for p in self.params]
        dh = dy[:, None] @ self.Wy.T; dc = np.zeros_like(dh)
        for t in reversed(range(len(cache))):
            x, h_prev, c_prev, i, f, o, g, c = cache[t]
            tanh_c = np.tanh(c)
            do = dh * tanh_c
            dc_total = dc + dh * o * (1 - tanh_c ** 2)
            df, di, dg = dc_total * c_prev, dc_total * g, dc_total * i
            dc = dc_total * f
            dgates = np.concatenate([di*i*(1-i), df*f*(1-f), do*o*(1-o), dg*(1-g**2)], axis=1)
            grads[0] += x.T @ dgates
            grads[1] += h_prev.T @ dgates
            grads[2] += dgates.sum(axis=0)
            dh = dgates @ self.Wh.T
        grads[3], grads[4] = h.T @ dy[:, None], np.array([dy.sum()])
        return grads


class GRU(_Adam):
    """GRU with same interface/hyperparameters as LSTM (hidden=32, seq=24)."""
    def __init__(self, din=4, hid=HID, rng=None):
        rng = rng or np.random.default_rng(42)
        self.hid = hid
        s = lambda *sh: rng.normal(0, np.sqrt(1.0 / sh[0]), sh)
        self.Wx, self.Wh = s(din, 3 * hid), s(hid, 3 * hid)
        self.b = np.zeros(3 * hid)
        self.Wy, self.by = s(hid, 1), np.zeros(1)
        self.params = [self.Wx, self.Wh, self.b, self.Wy, self.by]
        self._init_adam()

    def forward(self, X, train=False):
        B, T, _ = X.shape; H = self.hid
        h = np.zeros((B, H)); cache = []
        for t in range(T):
            gx = X[:, t] @ self.Wx + self.b
            gh = h @ self.Wh
            z = sigmoid(gx[:, :H] + gh[:, :H])          # update gate
            r = sigmoid(gx[:, H:2*H] + gh[:, H:2*H])    # reset gate
            n = np.tanh(gx[:, 2*H:] + r * gh[:, 2*H:])  # candidate
            h_new = (1 - z) * n + z * h
            if train:
                cache.append((X[:, t], h, z, r, n, gh[:, 2*H:]))
            h = h_new
        return (h @ self.Wy + self.by)[:, 0], (cache, h)

    def backward(self, cache_h, dy):
        cache, h = cache_h; H = self.hid
        grads = [np.zeros_like(p) for p in self.params]
        dh = dy[:, None] @ self.Wy.T
        for t in reversed(range(len(cache))):
            x, h_prev, z, r, n, gh_n = cache[t]
            dz = dh * (h_prev - n)
            dn = dh * (1 - z)
            dh_prev = dh * z
            dn_raw = dn * (1 - n ** 2)
            dr = dn_raw * gh_n
            dgh_n = dn_raw * r
            dz_raw = dz * z * (1 - z)
            dr_raw = dr * r * (1 - r)
            dgx = np.concatenate([dz_raw, dr_raw, dn_raw], axis=1)
            dgh = np.concatenate([dz_raw, dr_raw, dgh_n], axis=1)
            grads[0] += x.T @ dgx
            grads[1] += h_prev.T @ dgh
            grads[2] += dgx.sum(axis=0)
            dh = dh_prev + dgh @ self.Wh.T
        grads[3], grads[4] = h.T @ dy[:, None], np.array([dy.sum()])
        return grads


def train_recurrent(model, Z, epochs=8, bs=1024, lr0=0.003, seed=42):
    rng = np.random.default_rng(seed)
    Xtr, ytr, _ = make_windows(Z, list(range(SEQ + 143, TRAIN_END, 2)))
    for ep in range(epochs):
        lr = lr0 * (0.5 ** (ep // 4))
        perm = rng.permutation(len(Xtr)); losses = []
        for i in range(0, len(Xtr), bs):
            idx = perm[i:i + bs]
            yhat, cache = model.forward(Xtr[idx], train=True)
            err = yhat - ytr[idx]
            losses.append(np.mean(err ** 2))
            model.adam(model.backward(cache, 2 * err / len(idx)), lr)
        print(f"epoch {ep+1}/{epochs} train MSE(z) {np.mean(losses):.4f}", flush=True)
    return model


def predict_batched(model, X):
    return np.concatenate([model.forward(X[i:i+4096])[0]
                             for i in range(0, len(X), 4096)])


def mae_1step_recurrent(model, S, Z, mu, sd):
    Xte, yte, cell = make_windows(Z, list(range(TRAIN_END, S.shape[0])))
    pred = predict_batched(model, Xte) * sd[cell] + mu[cell]
    truth = yte * sd[cell] + mu[cell]
    return float(np.mean(np.abs(pred - truth)))


def rollout_recurrent(model, S, Z, mu, sd, horizon, stride=None):
    """Recursive rollout from test starts; returns MAE averaged over horizon."""
    T = S.shape[0]
    stride = stride or horizon
    errs = []
    for start in range(TRAIN_END, T - horizon, stride):
        hist = [row.copy() for row in Z[:start]]
        preds = []
        for k in range(horizon):
            pz, _ = model.forward(window_from_hist(hist, start + k, S.shape[1]))
            preds.append(pz); hist.append(pz)
        pred = np.array(preds).T * sd[:, None] + mu[:, None]
        errs.append(np.abs(pred - S[start:start + horizon].T))
    return float(np.mean(np.concatenate([e.ravel() for e in errs])))


def ridge_weights(Z):
    """Per-cell ridge on lags [1,2,3,6,12,144] + time-of-day. Returns (K,9)."""
    K = Z.shape[1]; W = []
    for j in range(K):
        z = Z[:, j]
        A = np.array([[z[t - lag] for lag in LAGS] +
                      [np.sin(2*np.pi*(t % 144)/144), np.cos(2*np.pi*(t % 144)/144), 1.0]
                      for t in range(144, TRAIN_END)])
        W.append(np.linalg.solve(A.T @ A + np.eye(A.shape[1]), A.T @ z[144:TRAIN_END]))
    return np.array(W)


def rollout_ridge(W, S, Z, mu, sd, horizon, stride=None):
    T, K = S.shape
    stride = stride or horizon
    errs = []
    for start in range(TRAIN_END, T - horizon, stride):
        hist = [row.copy() for row in Z[:start]]
        preds = []
        for k in range(horizon):
            t = start + k
            H = np.array(hist)
            F = np.stack([H[t - lag] for lag in LAGS] +
                         [np.full(K, np.sin(2*np.pi*(t % 144)/144)),
                          np.full(K, np.cos(2*np.pi*(t % 144)/144)),
                          np.ones(K)], axis=1)          # (K,9)
            pz = np.einsum("kj,kj->k", F, W)
            preds.append(pz); hist.append(pz)
        pred = np.array(preds).T * sd[:, None] + mu[:, None]
        errs.append(np.abs(pred - S[start:start + horizon].T))
    return float(np.mean(np.concatenate([e.ravel() for e in errs])))


def rollout_seasonal(S, horizon, stride=None):
    T = S.shape[0]
    stride = stride or horizon
    errs = [np.abs(S[start-144:start-144+horizon] - S[start:start+horizon])
            for start in range(TRAIN_END, T - horizon, stride)]
    return float(np.mean(np.concatenate([e.ravel() for e in errs])))
