from dataclasses import dataclass

import torch
import tyro
from sb3_contrib import TRPO
from stable_baselines3 import A2C
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecNormalize

from run_io import RunIO


@dataclass
class Args:
    algo: str = "a2c"
    """a2c | trpo"""
    env_id: str = "Hopper-v4"
    seed: int = 0
    run_dir: str = "results/raw/debug"
    total_timesteps: int = 1000000
    gamma: float = 0.99
    n_envs: int = 1
    n_steps: int = 5
    learning_rate: float = 7e-4
    gae_lambda: float = 1.0
    batch_size: int = 128
    cg_max_steps: int = 25
    cg_damping: float = 0.1
    n_critic_updates: int = 20
    target_kl: float = 0.01
    sub_sampling_factor: int = 1


class LogEpisodes(BaseCallback):
    def __init__(self, run_io):
        super().__init__()
        self.run_io = run_io

    def _on_step(self):
        for info in self.locals["infos"]:
            if "episode" in info:
                self.run_io.train_episode(self.num_timesteps, info["episode"]["r"], info["episode"]["l"])
        return True


if __name__ == "__main__":
    args = tyro.cli(Args)
    torch.set_num_threads(1)
    run_io = RunIO(args.run_dir, args, "cpu")
    env = VecNormalize(make_vec_env(args.env_id, n_envs=args.n_envs, seed=args.seed), gamma=args.gamma)
    common = dict(
        policy="MlpPolicy", env=env, seed=args.seed, device="cpu", gamma=args.gamma,
        n_steps=args.n_steps, learning_rate=args.learning_rate, gae_lambda=args.gae_lambda,
    )
    if args.algo == "a2c":
        model = A2C(**common)
    else:
        assert args.algo == "trpo"
        model = TRPO(
            **common, batch_size=args.batch_size, cg_max_steps=args.cg_max_steps, cg_damping=args.cg_damping,
            n_critic_updates=args.n_critic_updates, target_kl=args.target_kl, sub_sampling_factor=args.sub_sampling_factor,
        )
    model.learn(args.total_timesteps, callback=LogEpisodes(run_io))
    model.save(f"{args.run_dir}/model.zip")
    run_io.finish(model.num_timesteps)
