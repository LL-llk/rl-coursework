import os
os.environ["OMP_NUM_THREADS"] = "1"
import csv
import sys
from multiprocessing import Pool
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from delay import DelayedObs
from openai_style import ObsStat, np_forward, mlp
from predictor import Predictor

ENVS = ("HalfCheetah-v4", "Hopper-v4", "InvertedDoublePendulum-v4", "InvertedPendulum-v4", "Reacher-v4", "Swimmer-v4", "Walker2d-v4")
TRAINED, DELAYS, EPISODES = 4, (2, 3, 4, 5, 6), 20


def job(x):
    arm, env_id, seed = x
    torch.set_num_threads(1)
    d = torch.load(ROOT / f"results/raw/predict_test/k4_{arm}_{env_id}_s{seed}/model.pt", weights_only=False)
    w = d["pi"]
    net = mlp(w["mean.0.weight"].shape[1], w["mean.0.weight"].shape[0], w["mean.4.weight"].shape[0], 0.01)
    net.load_state_dict({k[5:]: v for k, v in w.items() if k.startswith("mean.")})
    act, stat = np_forward(net), ObsStat(1)
    vars(stat).update(d["obs_stat"])
    predict = None
    if arm == "M":
        n_act, n_obs = w["mean.4.weight"].shape[0], w["mean.0.weight"].shape[1]
        p = Predictor(n_obs, n_act, TRAINED, 1)
        p.net.load_state_dict(d["predictor"])
        p.mean, p.std, p.dstd = d["predictor_norm"]
        p.trained = True
        predict = p.forward_fn()
    rows = []
    for k in DELAYS:
        for mode in ("M_fixed", "M_informed") if arm == "M" else (arm,):
            env = DelayedObs(gym.make(env_id), k, 4 if arm in "HM" else 0)
            n, na = env.unwrapped.observation_space.shape[0], env.action_space.shape[0]
            for ep in range(EPISODES):
                (ob, info), done, total, t = env.reset(seed=1_000_000 + ep), False, 0.0, 0
                while not done:
                    if arm != "M":
                        z = ob
                    elif mode == "M_informed":
                        z = predict(ob[:n], info["since"])
                    else:
                        z = predict(ob[:n], ob[n:].reshape(4, na)[::-1][4 - min(t, 4) :])
                    ob, r, term, trunc, info = env.step(act(stat(z)).astype(np.float32))
                    total, done, t = total + r, term or trunc, t + 1
                rows.append((mode, env_id, seed, k, ep, total, t))
    return rows


if __name__ == "__main__":
    jobs = [(a, e, s) for a in "PHM" for e in ENVS for s in range(20, 30)]
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 22) as pool, open(ROOT / "results/raw/changed_delay.csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["arm", "env", "seed", "true_delay", "episode", "episodic_return", "length"])
        for rows in pool.imap(job, jobs):
            out.writerows(rows)
    print("changed delay done")
