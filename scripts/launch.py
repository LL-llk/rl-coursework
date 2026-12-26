import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def finished(run_dir):
    meta = run_dir / "meta.json"
    return meta.exists() and json.loads(meta.read_text())["status"] == "finished"


def run(run_dir, env_id, seed, args):
    if finished(run_dir):
        print(f"skip {run_dir.name} (finished)", flush=True)
        return 0
    cmd = [sys.executable, "-u", str(ROOT / "src/ppo_continuous_action.py")]
    cmd += ["--env-id", env_id, "--seed", str(seed), "--run-dir", str(run_dir.relative_to(ROOT))]
    for key, value in args.items():
        flag = key.replace("_", "-")
        cmd += [f"--{flag}" if value else f"--no-{flag}"] if isinstance(value, bool) else [f"--{flag}", str(value)]
    run_dir.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    print(f"start {run_dir.name}", flush=True)
    with open(run_dir / "stdout.log", "w") as log:
        code = subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
    print(f"{'done' if code == 0 else f'FAILED ({code})'} {run_dir.name}", flush=True)
    return code


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("config")
    p.add_argument("--out", default="results/raw")
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--envs", nargs="+", help="only these envs of the config")
    a = p.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    with ThreadPoolExecutor(a.jobs) as pool:
        futures = [
            pool.submit(run, ROOT / a.out / cfg["name_format"].format(env=e, seed=s, variant=v), e, s, {**cfg["args"], **extra})
            for v, extra in cfg.get("variants", {"": {}}).items()
            for s in cfg["seeds"]
            for e in cfg["envs"]
            if a.envs is None or e in a.envs
        ]
    sys.exit(any(f.result() for f in futures))
