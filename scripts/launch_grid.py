import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def run(script, run_dir, env_id, seed, args):
    meta = run_dir / "meta.json"
    if meta.exists() and json.loads(meta.read_text())["status"] == "finished":
        return 0
    cmd = [sys.executable, "-u", str(ROOT / script)]
    cmd += ["--env-id", env_id, "--seed", str(seed), "--run-dir", str(run_dir.relative_to(ROOT))]
    for key, value in args.items():
        flag = key.replace("_", "-")
        cmd += [f"--{flag}" if value else f"--no-{flag}"] if isinstance(value, bool) else [f"--{flag}", str(value)]
    run_dir.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    with open(run_dir / "stdout.log", "w") as log:
        code = subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
    print(f"{'done' if code == 0 else f'FAILED ({code})'} {run_dir.name}", flush=True)
    return code


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("config")
    p.add_argument("--out", required=True, help="output folder relative to the repository")
    p.add_argument("--jobs", type=int, required=True)
    p.add_argument("--envs", nargs="*", help="subset of envs")
    p.add_argument("--seeds", nargs="*", type=int, help="subset of seeds")
    p.add_argument("--total-timesteps", type=int, help="override, for smoke tests only")
    p.add_argument("--cpu", action="store_true", help="train on the CPU regardless of the config (recorded in config.yaml)")
    a = p.parse_args()
    cfg = yaml.safe_load((ROOT / a.config).read_text())
    if a.total_timesteps:
        cfg["args"]["total_timesteps"] = a.total_timesteps
    if a.cpu:
        cfg["args"]["cuda"] = False
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    with ThreadPoolExecutor(a.jobs) as pool:
        futures = [
            pool.submit(
                run, cfg["script"], ROOT / a.out / cfg["name_format"].format(variant=v, env=e, seed=s), e, s, {**cfg["args"], **o}
            )
            for v, o in cfg["variants"].items()
            for s in (a.seeds if a.seeds is not None else cfg["seeds"])
            for e in (a.envs or cfg["envs"])
        ]
    failed = sum(bool(f.result()) for f in futures)
    print(f"finished: {len(futures) - failed} ok, {failed} failed", flush=True)
    sys.exit(bool(failed))
