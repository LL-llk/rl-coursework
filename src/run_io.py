import csv
import importlib.metadata
import json
import os
import platform
import sys
import time

import gymnasium as gym
import numpy as np
import torch
import yaml


def find_obs_rms(env):
    while not isinstance(env, gym.wrappers.NormalizeObservation):
        env = env.env
    return env.obs_rms, env.epsilon


def evaluate(agent, env_id, obs_rms, epsilon, device, episodes, seed):
    env = gym.wrappers.ClipAction(gym.wrappers.FlattenObservation(gym.make(env_id)))
    mean, std = obs_rms.mean.copy(), np.sqrt(obs_rms.var + epsilon)
    returns, lengths = [], []
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        done, total, length = False, 0.0, 0
        while not done:
            x = np.clip((obs - mean) / std, -10, 10)
            with torch.no_grad():
                action = agent.actor_mean(torch.as_tensor(x, dtype=torch.float32, device=device).reshape(1, -1))
            obs, reward, terminated, truncated, _ = env.step(action.cpu().numpy()[0])
            total, length, done = total + float(reward), length + 1, terminated or truncated
        returns.append(total)
        lengths.append(length)
    env.close()
    return returns, lengths


def _cpu_name():
    try:
        with open("/proc/cpuinfo") as f:
            return next(line.split(":", 1)[1].strip() for line in f if line.startswith("model name"))
    except (OSError, StopIteration):
        return platform.processor()


def _version(package):
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


class RunIO:

    def __init__(self, run_dir, args, device):
        os.makedirs(run_dir, exist_ok=True)
        self.dir = run_dir
        self.start = time.time()
        with open(os.path.join(run_dir, "config.yaml"), "w") as f:
            yaml.safe_dump(dict(vars(args)), f, sort_keys=True)
        self._train_f = open(os.path.join(run_dir, "train.csv"), "w", newline="")
        self._eval_f = open(os.path.join(run_dir, "eval.csv"), "w", newline="")
        self._train, self._eval = csv.writer(self._train_f), csv.writer(self._eval_f)
        self._train.writerow(["global_step", "episodic_return", "episodic_length"])
        self._eval.writerow(["global_step", "episode", "episodic_return", "episodic_length"])
        self.meta = {
            "status": "running",
            "seed": args.seed,
            "command": sys.argv,
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "python": platform.python_version(),
            **{name: _version(name) for name in ("torch", "gymnasium", "mujoco", "envpool", "numpy")},
            "platform": platform.platform(),
            "cpu": _cpu_name(),
            "device": str(device),
            "gpu": torch.cuda.get_device_name() if str(device) == "cuda" else None,
            "torch_threads": torch.get_num_threads(),
        }
        self._write_meta()

    def _write_meta(self):
        with open(os.path.join(self.dir, "meta.json"), "w") as f:
            json.dump(self.meta, f, indent=2)

    def train_episode(self, step, ret, length):
        self._train.writerow([step, float(np.asarray(ret).item()), int(np.asarray(length).item())])

    def eval_episodes(self, step, returns, lengths):
        for i, (r, n) in enumerate(zip(returns, lengths)):
            self._eval.writerow([step, i, r, n])
        self._eval_f.flush()
        self._train_f.flush()

    def flush(self):
        self._train_f.flush()

    def finish(self, global_step):
        self._train_f.close()
        self._eval_f.close()
        self.meta.update(status="finished", global_step=global_step, wall_seconds=round(time.time() - self.start, 1))
        self._write_meta()
