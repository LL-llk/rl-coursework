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
from predictor import Belief, Predictor

ENVS = ("InvertedDoublePendulum-v4", "Hopper-v4", "Walker2d-v4")
ARMS = ("P", "H", "M", "Mema", "F")
K, OUT = 4, ROOT / "results/raw/traces"


def job(x):
    arm, env_id, seed = x
    torch.set_num_threads(1)
    run = ROOT / f"results/raw/filter_test/k4_n0_{arm}_{env_id}_s{seed}"
    d = torch.load(run / "model.pt", weights_only=False)
    w = d["pi"]
    net = mlp(w["mean.0.weight"].shape[1], w["mean.0.weight"].shape[0], w["mean.4.weight"].shape[0], 0.01)
    net.load_state_dict({k[5:]: v for k, v in w.items() if k.startswith("mean.")})
    act, stat = np_forward(net), ObsStat(1)
    vars(stat).update(d["obs_stat"])
    env = DelayedObs(gym.make(env_id), K, 4 if arm == "H" else 0, 0, None, None, 40_000 + seed)
    n_now, n_act = env.unwrapped.observation_space.shape[0], env.action_space.shape[0]
    predict, belief = None, None
    if arm in ("M", "Mema", "F"):
        p = Predictor(n_now, n_act, K, 1, window=8 if arm == "F" else 0)
        for q, v in zip(p.params, d["predictor_acting"]):
            q.data = torch.as_tensor(v)
        p.mean, p.std, p.dstd = d["predictor_norm"]
        p.trained = True
        predict = p.forward_fn()
        belief = Belief(K) if arm == "F" else None
    lo, hi = env.action_space.low, env.action_space.high
    (ob, info), done, total = env.reset(seed=1_000_000), False, 0.0
    if belief:
        belief.reset(info["now"])
    now, seen, rew = [], [], []
    while not done:
        z = predict(belief.q[0] if belief else ob[:n_now], info["since"]) if predict else ob
        now.append(info["now"]), seen.append(np.asarray(z)[:n_now])
        a = act(stat(z)).astype(np.float32)
        ob, r, term, trunc, info = env.step(a)
        if belief:
            belief.step(predict, info["now"], np.clip(a, lo, hi))
        total, done = total + r, term or trunc
        rew.append(r)
    np.savez_compressed(OUT / f"{run.name}.npz", now=np.array(now), seen=np.array(seen), reward=np.array(rew))
    with open(run / "eval.csv") as f:
        logged = float(list(csv.DictReader(f))[0]["episodic_return"])
    return arm, env_id, seed, total, logged, len(rew)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(a, e, s) for a in ARMS for e in ENVS for s in range(40, 50)]
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 3) as pool, open(OUT / "check.csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["arm", "env", "seed", "replayed_return", "logged_return", "length"])
        for row in pool.imap(job, jobs):
            out.writerow(row)
            print(*row, "OK" if abs(row[3] - row[4]) < 1e-6 * max(1, abs(row[4])) else "MISMATCH", flush=True)
    print("traces done")
