import sys
from pathlib import Path

import gymnasium as gym
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from delay import DelayedObs

std = np.linspace(0.01, 0.5, 11)
env, ref = DelayedObs(gym.make("Hopper-v4"), 2, obs_std=std, obs_seed=1), gym.make("Hopper-v4")
rng, diff = np.random.default_rng(0), []
for ep in range(300):
    (v, info), (o, _) = env.reset(seed=ep), ref.reset(seed=ep)
    nows, done = [info["now"]], False
    diff.append(info["now"] - o)
    while not done:
        a = rng.normal(size=3).astype(np.float32)
        (v, r, d, tr, info), (o, r2, d2, tr2, _) = env.step(a), ref.step(a)
        assert (r, d, tr) == (r2, d2, tr2)
        nows.append(info["now"]), diff.append(info["now"] - o)
        assert np.array_equal(v, nows[max(len(nows) - 3, 0)])
        done = d or tr
diff = np.array(diff)
assert np.allclose(diff.std(0), std, rtol=0.05) and (abs(diff.mean(0)) < 0.05 * std).all() and abs(np.corrcoef(diff[1:, 5], diff[:-1, 5])[0, 1]) < 0.05
print("ok", len(diff))
