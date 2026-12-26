from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import tyro

from delay import DelayedObs
from run_io import RunIO


@dataclass
class Args:
    env_id: str = "Hopper-v4"
    seed: int = 0
    run_dir: str = "results/raw/debug"
    total_timesteps: int = 1_000_000
    delay: int = 0
    hidden: int = 256
    gamma: float = 0.99
    learning_rate: float = 3e-4
    batch_size: int = 256
    tau: float = 0.005
    learning_starts: int = 5000
    eval_episodes: int = 20


def mlp(n_in, hidden, n_out):
    return nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, n_out))


class Actor(nn.Module):

    def __init__(self, n_in, hidden, n_act):
        super().__init__()
        self.net = mlp(n_in, hidden, 2 * n_act)

    def forward(self, x):
        mean, logstd = self.net(x).chunk(2, -1)
        logstd = logstd.clamp(-20, 2)
        u = mean + logstd.exp() * torch.randn_like(mean)
        logp = (-0.5 * ((u - mean) / logstd.exp()) ** 2 - logstd - 0.5 * np.log(2 * np.pi) - 2 * (np.log(2) - u - F.softplus(-2 * u))).sum(-1)
        return torch.tanh(u), logp


if __name__ == "__main__":
    args = tyro.cli(Args)
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    make_env = lambda: DelayedObs(gym.make(args.env_id), args.delay, args.delay)
    env = make_env()
    n_s, n_x, n_act = env.unwrapped.observation_space.shape[0], env.observation_space.shape[0], env.action_space.shape[0]
    scale = env.action_space.high
    assert np.allclose(env.action_space.low, -scale)
    actor = Actor(n_x, args.hidden, n_act)
    q = nn.ModuleList([mlp(n_s + n_act, args.hidden, 1) for _ in range(2)])
    q_target = nn.ModuleList([mlp(n_s + n_act, args.hidden, 1) for _ in range(2)])
    q_target.load_state_dict(q.state_dict())
    log_alpha = torch.zeros(1, requires_grad=True)
    opt_pi, opt_q = torch.optim.Adam(actor.parameters(), args.learning_rate), torch.optim.Adam(q.parameters(), args.learning_rate)
    opt_a = torch.optim.Adam([log_alpha], args.learning_rate)
    qp, tp = list(q.parameters()), list(q_target.parameters())

    N = args.total_timesteps
    S, S2, X, X2 = (np.zeros((N, n), np.float32) for n in (n_s, n_s, n_x, n_x))
    A, R, D = np.zeros((N, n_act), np.float32), np.zeros(N, np.float32), np.zeros(N, np.float32)
    io = RunIO(args.run_dir, args, "cpu")

    def unit(x):
        x = x.astype(np.float32)
        x[n_s:] /= np.tile(scale, args.delay) if args.delay else 1
        return x

    ob, info = env.reset(seed=args.seed)
    ep_ret, ep_len = 0.0, 0
    for t in range(N):
        if t < args.learning_starts:
            a = rng.uniform(-1, 1, n_act).astype(np.float32)
        else:
            with torch.no_grad():
                a = actor(torch.as_tensor(unit(ob))[None])[0][0].numpy()
        S[t], X[t], A[t] = info["now"], unit(ob), a
        ob, R[t], term, trunc, info = env.step(a * scale)
        S2[t], X2[t], D[t] = info["now"], unit(ob), term
        ep_ret, ep_len = ep_ret + float(R[t]), ep_len + 1
        if term or trunc:
            io.train_episode(t + 1, ep_ret, ep_len)
            ep_ret, ep_len = 0.0, 0
            ob, info = env.reset()
        if t >= args.learning_starts:
            i = rng.integers(0, t + 1, args.batch_size)
            s, s2, x, x2, act, r, d = (torch.as_tensor(v[i]) for v in (S, S2, X, X2, A, R, D))
            alpha = log_alpha.detach().exp()
            with torch.no_grad():
                a2, logp2 = actor(x2)
                z2 = torch.cat([s2, a2], 1)
                target = r + args.gamma * (1 - d) * (torch.min(q_target[0](z2), q_target[1](z2))[:, 0] - alpha * logp2)
            z = torch.cat([s, act], 1)
            loss_q = sum(((net(z)[:, 0] - target) ** 2).mean() / 2 for net in q)
            opt_q.zero_grad(), loss_q.backward(), opt_q.step()
            new_a, logp = actor(x)
            z = torch.cat([s, new_a], 1)
            for p in qp:
                p.requires_grad_(False)
            loss_pi = (alpha * logp - torch.min(q[0](z), q[1](z))[:, 0]).mean()
            opt_pi.zero_grad(), loss_pi.backward(), opt_pi.step()
            for p in qp:
                p.requires_grad_(True)
            loss_a = -(log_alpha.exp() * (logp.detach() - n_act)).mean()
            opt_a.zero_grad(), loss_a.backward(), opt_a.step()
            with torch.no_grad():
                torch._foreach_lerp_(tp, qp, args.tau)
        if (t + 1) % 10_000 == 0:
            print(f"step={t + 1} alpha={log_alpha.exp().item():.4g}" + (f" loss_q={loss_q.item():.4g}" if t >= args.learning_starts else ""), flush=True)
            io.flush()
    torch.save({"actor": actor.state_dict(), "q": q.state_dict()}, f"{args.run_dir}/model.pt")
    eval_env, rets, lens = make_env(), [], []
    for ep in range(args.eval_episodes):
        (ob, info), done, total, n = eval_env.reset(seed=1_000_000 + ep), False, 0.0, 0
        while not done:
            with torch.no_grad():
                a = torch.tanh(actor.net(torch.as_tensor(unit(ob)))[:n_act]).numpy()
            ob, r, term, trunc, info = eval_env.step(a * scale)
            total, n, done = total + r, n + 1, term or trunc
        rets.append(total), lens.append(n)
    io.eval_episodes(N, rets, lens)
    io.finish(N)
