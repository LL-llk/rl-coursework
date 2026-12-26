from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import tyro

from run_io import RunIO


@dataclass
class Args:
    env_id: str = "Hopper-v4"
    seed: int = 0
    run_dir: str = "results/raw/debug"
    total_timesteps: int = 1000000
    batch_size: int = 50
    elite_frac: float = 0.2
    initial_std: float = 1.0


if __name__ == "__main__":
    args = tyro.cli(Args)
    run_io = RunIO(args.run_dir, args, "cpu")
    rng = np.random.default_rng(args.seed)
    env = gym.wrappers.ClipAction(gym.make(args.env_id))
    obs_dim, act_dim = env.observation_space.shape[0], env.action_space.shape[0]
    rms = gym.wrappers.normalize.RunningMeanStd(shape=(obs_dim,))
    mean, std = np.zeros((obs_dim + 1) * act_dim), np.full((obs_dim + 1) * act_dim, args.initial_std)
    step, episode = 0, 0
    while step < args.total_timesteps:
        thetas = mean + std * rng.standard_normal((args.batch_size, mean.size))
        obs_mean, obs_std = rms.mean.copy(), np.sqrt(rms.var + 1e-8)
        scores = []
        for theta in thetas:
            w, b = theta[: obs_dim * act_dim].reshape(act_dim, obs_dim), theta[obs_dim * act_dim :]
            obs, _ = env.reset(seed=args.seed if episode == 0 else None)
            seen, total, length, done = [obs], 0.0, 0, False
            while not done:
                x = np.clip((obs - obs_mean) / obs_std, -10, 10)
                obs, reward, terminated, truncated, _ = env.step((w @ x + b).astype(np.float32))
                seen.append(obs)
                total, length, done = total + float(reward), length + 1, terminated or truncated
            step, episode = step + length, episode + 1
            rms.update(np.array(seen))
            run_io.train_episode(step, total, length)
            scores.append(total)
            if step >= args.total_timesteps:
                break
        if len(scores) == args.batch_size:
            elite = thetas[np.argsort(scores)[-int(round(args.batch_size * args.elite_frac)) :]]
            mean, std = elite.mean(axis=0), elite.std(axis=0)
        print(f"global_step={step}, mean_return={np.mean(scores):.1f}, best={np.max(scores):.1f}", flush=True)
        run_io.flush()
    np.savez(f"{args.run_dir}/model.npz", mean=mean, std=std, obs_mean=rms.mean, obs_var=rms.var)
    run_io.finish(step)
