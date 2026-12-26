import csv
import sys

import gymnasium as gym
import numpy as np

ENVS = ["HalfCheetah-v4", "Hopper-v4", "InvertedDoublePendulum-v4", "InvertedPendulum-v4", "Reacher-v4", "Swimmer-v4", "Walker2d-v4"]
w = csv.writer(open(sys.argv[1], "w", newline=""))
w.writerow(["env", "policy", "episode", "episodic_return", "episodic_length"])
for name in ENVS:
    env, rng = gym.make(name), np.random.default_rng(0)
    for ep in range(100):
        env.reset(seed=100000 + ep)
        total, n, done = 0.0, 0, False
        while not done:
            _, r, term, trunc, _ = env.step(rng.standard_normal(env.action_space.shape).astype(np.float32))
            total, n, done = total + float(r), n + 1, term or trunc
        w.writerow([name, "gaussian_raw", ep, total, n])
