import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from predictor import Belief, Predictor

torch.manual_seed(0), torch.set_num_threads(1)
rng, k, n = np.random.default_rng(0), 4, 20_000
A, B = np.array([[1.0, 0.1, 0.0], [-0.1, 0.98, 0.05], [0.0, -0.05, 0.97]]), rng.normal(size=(3, 2)) * 0.1
x, clean, clean2 = np.zeros(3), np.zeros((n, 3)), np.zeros((n, 3))
a, end = rng.uniform(-1, 1, (n, 2)), rng.random(n) < 0.005
for i in range(n):
    clean[i], clean2[i] = x, A @ x + B @ a[i]
    x = rng.normal(size=3) * 0.3 if end[i] else clean2[i]
noise = 0.3 * clean.std(0)
s = clean + noise * rng.standard_normal((n, 3))
s2 = np.where(end[:, None], clean2 + noise * rng.standard_normal((n, 3)), np.roll(s, -1, 0))


def errors(m):
    f, b, out, now, t = m.forward_fn(), Belief(k), [], [], 0
    for i in range(6000):
        if t == 0:
            b.reset(s[i])
        assert not m.window or len(b.q) == min(t, k) + 1
        out.append(f(b.q[0] if m.window else s[i - min(t, k)], a[i - min(t, k) : i]) - clean[i])
        now.append(b.q[-1] - clean[i])
        t = 0 if end[i] else t + 1
        if t and m.window:
            b.step(f, s[i + 1], a[i])
    return np.mean(np.square(out)), np.mean(np.square(now))


def fit(**kw):
    m = Predictor(3, 2, k, n, **kw)
    m.add(s, a, s2, end)
    m.train(1500)
    return m


plain, filt, diag, direct = fit(), fit(window=8, ema=0.99), fit(window=8, gain="diag"), fit(direct=True)
e = {name: errors(m)[0] for name, m in dict(plain=plain, filt=filt, diag=diag, direct=direct).items()}
raw = np.mean(noise**2)
print(e, "filtered now", errors(filt)[1], "raw noise", raw, "gain", np.diag(filt.avg[-1].numpy()).round(2))
assert e["filt"] < 0.6 * e["plain"] and e["diag"] < 0.8 * e["plain"] and errors(filt)[1] < 0.6 * raw
assert e["direct"] < 1.6 * e["plain"]

f, b1, b2 = filt.forward_fn(), Belief(k), Belief(k)
b1.reset(s[0]), b2.reset(s[0])
for t in range(1, 12):
    b1.step(f, s[t], a[t - 1]), b2.step(f, s[t] + (100.0 if t > 11 - k else 0.0), a[t - 1])
assert np.array_equal(b1.q[0], b2.q[0]) and not np.allclose(b1.q[1], b2.q[1])
print("ok")
