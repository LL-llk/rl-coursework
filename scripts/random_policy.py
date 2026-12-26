import csv
from pathlib import Path

import gymnasium as gym
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
EPISODES = 100

if __name__ == "__main__":
    envs = yaml.safe_load((ROOT / "configs/reproduction.yaml").read_text())["envs"]
    out = ROOT / "results/raw/random_policy.csv"
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["env", "policy", "episode", "episodic_return", "episodic_length"])
        for env_id in envs:
            env = gym.make(env_id)
            low, high = env.action_space.low, env.action_space.high
            for policy in ("uniform", "gaussian"):
                rng, rets = np.random.default_rng(0), []
                for ep in range(EPISODES):
                    env.reset(seed=ep)
                    done, total, n = False, 0.0, 0
                    while not done:
                        a = rng.uniform(low, high) if policy == "uniform" else np.clip(rng.normal(size=low.shape), low, high)
                        _, r, term, trunc, _ = env.step(a.astype(np.float32))
                        total, n, done = total + float(r), n + 1, term or trunc
                    w.writerow([env_id, policy, ep, total, n])
                    rets.append(total)
                print(f"{env_id:28s} {policy:9s} {np.mean(rets):10.2f} +- {np.std(rets):.2f}")
