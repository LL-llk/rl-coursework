from copy import deepcopy
from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import torch
import tyro
from torch.nn.utils import parameters_to_vector

from openai_style import ObsStat, Policy, mlp
from run_io import RunIO


@dataclass
class Args:
    env_id: str = "HalfCheetah-v4"
    seed: int = 0
    run_dir: str = "results/raw/debug"
    algo: str = "a2c"
    """a2c | cem"""
    total_timesteps: int = 1000000
    hidden: int = 64
    num_envs: int = 8
    num_steps: int = 5
    learning_rate: float = 7e-4
    gamma: float = 0.99
    gae_lambda: float = 1.0
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    anneal: bool = False
    adv_norm: bool = False
    trust_region: bool = False
    tr_delta: float = 1.0
    tr_alpha: float = 0.99
    """decay of the average policy"""
    batch_size: int = 200
    elite_frac: float = 0.2
    initial_std: float = 1.0


def weights(net):
    return [p.detach().numpy().T.copy() if p.ndim == 2 else p.detach().numpy().copy() for p in net.parameters()]


def forward(w, x):
    return np.tanh(np.tanh(x @ w[0] + w[1]) @ w[2] + w[3]) @ w[4] + w[5]


def trust_region_loss(pi, avg, obs, act, adv, delta):
    mean, logstd = pi.mean(obs), pi.logstd.expand(len(obs), -1)
    phi = torch.cat([mean, logstd], 1)
    leaf = phi.detach().requires_grad_()
    m, ls = leaf.chunk(2, 1)
    logp = (-0.5 * ((act - m) / ls.exp()) ** 2 - ls).sum(1)
    g = torch.autograd.grad((logp * adv).sum(), leaf)[0]
    with torch.no_grad():
        m0, ls0 = avg.mean(obs), avg.logstd.expand(len(obs), -1)
    m, ls = leaf.chunk(2, 1)
    kl = (ls - ls0 + ((2 * ls0).exp() + (m0 - m) ** 2) / (2 * (2 * ls).exp()) - 0.5).sum()
    k = torch.autograd.grad(kl, leaf)[0]
    scale = (((k * g).sum(1) - delta) / (k.square().sum(1) + 1e-10)).clamp(min=0)
    return -((g - scale[:, None] * k) * phi).sum(1).mean(), (scale > 0).float().mean().item()


def train_a2c(args, rng, io):
    E, T = args.num_envs, args.num_steps
    envs = [gym.make(args.env_id) for _ in range(E)]
    n_obs, n_act = envs[0].observation_space.shape[0], envs[0].action_space.shape[0]
    pi, vf, stat = Policy(n_obs, n_act, args.hidden), mlp(n_obs, args.hidden, 1, 1.0), ObsStat(n_obs)
    params = [*pi.parameters(), *vf.parameters()]
    opt = torch.optim.RMSprop(params, lr=args.learning_rate, alpha=0.99, eps=1e-5)
    avg, active = deepcopy(pi), 0.0
    ob = np.stack([e.reset(seed=args.seed * 1000 + i)[0] for i, e in enumerate(envs)])
    ep_ret, ep_len, step = np.zeros(E), np.zeros(E, int), 0
    while step < args.total_timesteps:
        obs, acts = np.zeros((T, E, n_obs)), np.zeros((T, E, n_act), np.float32)
        rews, ends, vals = np.zeros((T, E)), np.zeros((T, E)), np.zeros((T + 1, E))
        w_pi, w_vf, std = weights(pi.mean), weights(vf), pi.logstd.detach().exp().numpy()
        for t in range(T):
            z = stat(ob)
            a = (forward(w_pi, z) + std * rng.standard_normal((E, n_act))).astype(np.float32)
            obs[t], acts[t], vals[t] = ob, a, forward(w_vf, z)[:, 0]
            step += E
            for i, e in enumerate(envs):
                o, rews[t, i], term, trunc, _ = e.step(a[i])
                ep_ret[i] += rews[t, i]
                ep_len[i] += 1
                if term or trunc:
                    io.train_episode(step, ep_ret[i], ep_len[i])
                    ends[t, i], ep_ret[i], ep_len[i] = 1, 0.0, 0
                    o, _ = e.reset()
                ob[i] = o
        vals[T] = forward(w_vf, stat(ob))[:, 0]
        adv, last = np.zeros((T, E)), np.zeros(E)
        for t in reversed(range(T)):
            live = 1 - ends[t]
            last = rews[t] + args.gamma * vals[t + 1] * live - vals[t] + args.gamma * args.gae_lambda * live * last
            adv[t] = last
        o = torch.as_tensor(stat(obs.reshape(-1, n_obs)))
        ac = torch.as_tensor(acts.reshape(-1, n_act))
        ad = torch.as_tensor(adv.reshape(-1), dtype=torch.float32)
        ret = torch.as_tensor((adv + vals[:T]).reshape(-1), dtype=torch.float32)
        if args.adv_norm:
            ad = (ad - ad.mean()) / (ad.std() + 1e-8)
        if args.trust_region:
            pi_loss, active = trust_region_loss(pi, avg, o, ac, ad, args.tr_delta)
        else:
            pi_loss = -(pi.logp(o, ac) * ad).mean()
        if args.anneal:
            opt.param_groups[0]["lr"] = args.learning_rate * max(1 - step / args.total_timesteps, 0)
        loss = pi_loss + args.vf_coef * 0.5 * ((vf(o)[:, 0] - ret) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, args.max_grad_norm)
        opt.step()
        if args.trust_region:
            with torch.no_grad():
                for q, p in zip(avg.parameters(), pi.parameters()):
                    q.mul_(args.tr_alpha).add_(p, alpha=1 - args.tr_alpha)
        stat.update(obs.reshape(-1, n_obs))
        if step % (E * T * 500) == 0:
            print(f"step={step} std={pi.logstd.exp().mean().item():.4g} tr_active={active:.3g}", flush=True)
    return step


def train_cem(args, rng, io):
    env = gym.make(args.env_id)
    n_obs, n_act = env.observation_space.shape[0], env.action_space.shape[0]
    pi, stat = Policy(n_obs, n_act, args.hidden), ObsStat(n_obs)
    names = [(n, p.shape, p.numel()) for n, p in pi.named_parameters()]
    mean = parameters_to_vector(pi.parameters()).detach().double().numpy()
    std, step = np.full(mean.size, args.initial_std), 0
    ob, _ = env.reset(seed=args.seed)
    while step < args.total_timesteps:
        thetas, scores = mean + std * rng.standard_normal((args.batch_size, mean.size)), []
        for theta in thetas:
            p, k = {}, 0
            for n, shape, size in names:
                p[n], k = theta[k : k + size].reshape(shape), k + size
            w, sd = [p[f"mean.{i}.{s}"].T for i in (0, 2, 4) for s in ("weight", "bias")], np.exp(p["logstd"])
            seen, total, length, done = [], 0.0, 0, False
            while not done:
                seen.append(ob)
                a = forward(w, stat(ob)) + sd * rng.standard_normal(n_act)
                ob, r, term, trunc, _ = env.step(a.astype(np.float32))
                total, length, done = total + float(r), length + 1, term or trunc
            ob, _ = env.reset()
            stat.update(np.array(seen))
            step += length
            io.train_episode(step, total, length)
            scores.append(total)
            if step >= args.total_timesteps:
                break
        if len(scores) == args.batch_size:
            elite = thetas[np.argsort(scores)[-int(round(args.batch_size * args.elite_frac)) :]]
            mean, std = elite.mean(0), elite.std(0)
        print(f"step={step} mean_return={np.mean(scores):.1f} best={np.max(scores):.1f}", flush=True)
        io.flush()
    return step


if __name__ == "__main__":
    args = tyro.cli(Args)
    assert args.algo in ("a2c", "cem")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    io = RunIO(args.run_dir, args, "cpu")
    io.finish((train_a2c if args.algo == "a2c" else train_cem)(args, np.random.default_rng(args.seed), io))
