import sys
from pathlib import Path

import gymnasium as gym
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from delay import DelayedObs

for k, H, N in [(0, 0, 0), (3, 0, 0), (4, 4, 0), (4, 2, 0), (2, 5, 3), (0, 4, 0), (4, 0, 4)]:
    raw, env = gym.make("Hopper-v4"), DelayedObs(gym.make("Hopper-v4"), k, H, N)
    rng = np.random.default_rng(0)
    for episode in range(3):
        o, _ = raw.reset(seed=episode)
        x, _ = env.reset(seed=episode)
        obs, acts, done = [o], [], False
        while True:
            t = len(obs) - 1
            want = [obs[max(t - k - i, 0)] for i in range(N + 1)]
            want += [np.clip(acts[t - 1 - i], -1, 1) if t - 1 - i >= 0 else np.zeros(3) for i in range(H)]
            assert np.allclose(x, np.concatenate(want)) and x.shape == env.observation_space.shape, (k, H, N, t)
            if done:
                break
            a = rng.normal(size=3).astype(np.float32)
            o, r, term, trunc, _ = raw.step(a)
            x, r2, term2, trunc2, _ = env.step(a)
            assert (r, term, trunc) == (r2, term2, trunc2)
            obs.append(o), acts.append(a)
            done = term or trunc

raw, env = gym.make("Hopper-v4"), DelayedObs(gym.make("Hopper-v4"), 0, 4, 0, noise_seed=1)
raw.reset(seed=0), env.reset(seed=0)
prev = np.zeros(12)
for _ in range(10):
    a = np.full(3, 0.1, np.float32)
    o, *_ = raw.step(a)
    x, *_ = env.step(a)
    assert np.allclose(x[:11], o) and np.allclose(x[14:], prev[:9]) and np.abs(x[11:]).max() <= 1 and not np.allclose(x[11:14], a)
    prev = x[11:]
print("ok")
