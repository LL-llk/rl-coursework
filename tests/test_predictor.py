import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from delay import DelayedObs
from predictor import Predictor

k, env, ref = 4, DelayedObs(gym.make("Hopper-v4"), 4), gym.make("Hopper-v4")
rng = np.random.default_rng(0)
(view, info), (o, _) = env.reset(seed=0), ref.reset(seed=0)
seen, acts = [o], []
for t in range(60):
    assert np.array_equal(info["now"], seen[-1]) and np.array_equal(view, seen[max(len(seen) - 1 - k, 0)])
    assert len(info["since"]) == min(len(acts), k) and all(np.array_equal(x, y) for x, y in zip(info["since"], acts[-k:]))
    a = rng.normal(size=3).astype(np.float32) * 2
    (view, _, d, tr, info), (o, _, d2, _, _) = env.step(a), ref.step(a)
    seen.append(o), acts.append(np.clip(a, -1, 1))
    if d:
        assert d2 and np.array_equal(info["now"], o)
        (view, info), (o, _) = env.reset(seed=t), ref.reset(seed=t)
        seen, acts = [o], []

torch.manual_seed(0)
A, B, n = np.eye(3) + 0.1 * rng.normal(size=(3, 3)) - 0.1 * np.eye(3), rng.normal(size=(3, 2)) * 0.3, 8192
A *= 0.95 / max(abs(np.linalg.eigvals(A)))
m = Predictor(3, 2, k, n)
s, a, s2, end = np.zeros((n, 3)), rng.uniform(-1, 1, (n, 2)), np.zeros((n, 3)), rng.random(n) < 0.05
x = rng.normal(size=3)
for i in range(n):
    s[i] = x
    s2[i] = A @ x + B @ a[i]
    x = rng.normal(size=3) if end[i] else s2[i]
assert np.array_equal(m.forward_fn()(s[0], a[:4]), s[0])
m.add(s, a, s2, end)
m.train(1500)
f, pred, stale = m.forward_fn(), [], []
for i in range(0, 4000, 7):
    if not end[i : i + k].any():
        pred.append(f(s[i], a[i : i + k]) - s2[i + k - 1]), stale.append(s[i] - s2[i + k - 1])
pred, stale = np.mean(np.square(pred)), np.mean(np.square(stale))
assert pred < 0.01 * stale, (pred, stale)
assert np.array_equal(f(s[0], []), s[0].astype(np.float32))
print("ok", pred, stale)
