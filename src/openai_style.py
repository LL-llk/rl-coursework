import json
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import tyro
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from delay import DelayedObs
from predictor import Belief, Predictor
from run_io import RunIO


@dataclass
class Args:
    env_id: str = "HalfCheetah-v4"
    seed: int = 0
    run_dir: str = "results/raw/debug"
    algo: str = "ppo"
    """ppo | trpo | vpg"""
    total_timesteps: int = 1000000
    num_steps: int = 2048
    hidden: int = 64
    gamma: float = 0.99
    gae_lambda: float = 0.95
    minibatch_size: int = 64
    learning_rate: float = 3e-4
    adam_eps: float = 1e-5
    update_epochs: int = 10
    anneal: bool = False
    """linearly anneal the stepsize and the clipping range, as the August 2017 code does"""
    vf_clip: bool = False
    """half squared error with a clipped value update, as in the code released with the paper (da99706, 2017-07-20)"""
    objective: str = "clip"
    """none | clip | kl_fixed | kl_adaptive"""
    clip_coef: float = 0.2
    kl_beta: float = 1.0
    kl_target: float = 0.01
    obs_norm: bool = True
    adv_norm: str = "batch"
    """batch | minibatch | none"""
    delay: int = 0
    """observations arrive this many steps late"""
    act_history: int = 0
    """number of most recent actions given to policy and value function"""
    history_noise: bool = False
    """replace the past actions by random numbers (control)"""
    history_init: str = "normc"
    """normc | zero: first-layer weights of the past actions"""
    history_to: str = "both"
    """both | pi | vf: which network sees the past actions"""
    obs_history: int = 0
    """number of extra past observations given to policy and value function"""
    obs_noise: float = 0.0
    """sensor noise as a fraction of each observation's standard deviation (configs/obs_std.json)"""
    pi_input: str = "view"
    """view: delayed observation and history | pred: estimate of the current observation (src/predictor.py) | direct: the same with one network for all k steps"""
    vf_input: str = "view"
    """view | now: current observation, known once the batch is complete | nowview: both | filt: filtered current observation. The value function is only used for training"""
    model_steps: int = 200
    """gradient steps of the predictor per batch"""
    model_window: int = 0
    """> 0: learned filter for noisy observations, trained on this many steps with correction (src/predictor.py)"""
    model_gain: str = "full"
    """full | diag: gain of the filter"""
    model_ema: float = 0.0
    """act with a moving average of the predictor's weights"""
    eval_episodes: int = 0
    """episodes with the mean action after training, on separate reset seeds"""
    max_kl: float = 0.01
    cg_iters: int = 10
    cg_damping: float = 0.1
    trpo_train_logstd: bool = True
    vf_iters: int = 5
    vf_learning_rate: float = 1e-3
    desired_kl: float = 0.002


class ObsStat:

    def __init__(self, dim, enabled=True):
        self.enabled = enabled
        self.sum, self.sumsq, self.count = np.zeros(dim), np.full(dim, 1e-2), 1e-2

    def update(self, x):
        x = x.astype(np.float64)
        self.sum += x.sum(0)
        self.sumsq += np.square(x).sum(0)
        self.count += len(x)

    def __call__(self, x):
        if not self.enabled:
            return x.astype(np.float32)
        mean = self.sum / self.count
        std = np.sqrt(np.maximum(self.sumsq / self.count - mean**2, 1e-2))
        return np.clip((x - mean) / std, -5, 5).astype(np.float32)


def normc(layer, std):
    with torch.no_grad():
        layer.weight.normal_()
        layer.weight.mul_(std / layer.weight.norm(dim=1, keepdim=True))
        layer.bias.zero_()
    return layer


def mlp(n_in, hidden, n_out, final_std):
    return nn.Sequential(normc(nn.Linear(n_in, hidden), 1.0), nn.Tanh(), normc(nn.Linear(hidden, hidden), 1.0), nn.Tanh(),
                         normc(nn.Linear(hidden, n_out), final_std))


def ignore_last_inputs(net, n, std=1.0, forever=False):
    w = net[0].weight
    with torch.no_grad():
        w[:, -n:] = 0
        w.mul_(std / w.norm(dim=1, keepdim=True))
    if forever:
        mask = torch.ones_like(w)
        mask[:, -n:] = 0
        w.register_hook(lambda g: g * mask)


class Policy(nn.Module):
    def __init__(self, n_obs, n_act, hidden):
        super().__init__()
        self.mean = mlp(n_obs, hidden, n_act, 0.01)
        self.logstd = nn.Parameter(torch.zeros(n_act))

    def logp(self, obs, act):
        return (-0.5 * ((act - self.mean(obs)) / self.logstd.exp()) ** 2 - self.logstd - 0.5 * np.log(2 * np.pi)).sum(1)


def mean_kl(m0, ls0, m1, ls1):
    return (ls1 - ls0 + ((2 * ls0).exp() + (m0 - m1) ** 2) / (2 * (2 * ls1).exp()) - 0.5).sum(1).mean()


def np_forward(net):
    w = [p.detach().numpy().copy() for p in net.parameters()]
    return lambda x: w[4] @ np.tanh(w[2] @ np.tanh(w[0] @ x + w[1]) + w[3]) + w[5]


def minibatches(n, size, rng):
    idx = rng.permutation(n)
    for i in range(0, n - size + 1, size):
        yield torch.as_tensor(idx[i : i + size])


def trpo_step(pi, obs, act, adv, old_mean, old_logstd, old_logp, args):
    params = [p for n, p in pi.named_parameters() if args.trpo_train_logstd or n != "logstd"]
    flat = lambda gs: torch.cat([g.reshape(-1) for g in gs])
    surr = lambda: ((pi.logp(obs, act) - old_logp).exp() * adv).mean()
    before = surr()
    g = flat(torch.autograd.grad(before, params))
    if torch.allclose(g, torch.zeros_like(g)):
        return
    sub = slice(None, None, 5)
    kl = mean_kl(old_mean[sub], old_logstd, pi.mean(obs[sub]), pi.logstd)
    kl_grad = flat(torch.autograd.grad(kl, params, create_graph=True))

    def fvp(v):
        return flat(torch.autograd.grad(kl_grad @ v, params, retain_graph=True)) + args.cg_damping * v

    x, r, p = torch.zeros_like(g), g.clone(), g.clone()
    rr = r @ r
    for _ in range(args.cg_iters):
        z = fvp(p)
        a = rr / (p @ z)
        x, r = x + a * p, r - a * z
        new = r @ r
        p, rr = r + new / rr * p, new
        if rr < 1e-10:
            break
    full = x / torch.sqrt(0.5 * (x @ fvp(x)) / args.max_kl)
    theta, size = parameters_to_vector(params).detach().clone(), 1.0
    with torch.no_grad():
        for _ in range(10):
            vector_to_parameters(theta + size * full, params)
            gain = surr() - before
            d = mean_kl(old_mean, old_logstd, pi.mean(obs), pi.logstd)
            if torch.isfinite(gain) and torch.isfinite(d) and d <= args.max_kl * 1.5 and gain >= 0:
                return
            size *= 0.5
        vector_to_parameters(theta, params)


if __name__ == "__main__":
    args = tyro.cli(Args)
    assert args.algo in ("ppo", "trpo", "vpg") and args.objective in ("none", "clip", "kl_fixed", "kl_adaptive")
    assert args.adv_norm in ("batch", "minibatch", "none")
    assert args.history_init in ("normc", "zero") and args.history_to in ("both", "pi", "vf")
    assert args.act_history or (not args.history_noise and args.history_init == "normc" and args.history_to == "both")
    assert args.pi_input in ("view", "pred", "direct") and args.vf_input in ("view", "now", "nowview", "filt")
    assert args.delay or (args.pi_input == "view" and args.vf_input == "view") or args.model_window
    assert not args.model_window or args.pi_input == "pred"
    assert args.vf_input != "filt" or args.model_window
    assert args.vf_input == "view" or not args.vf_clip
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    obs_std = None
    if args.obs_noise:
        obs_std = args.obs_noise * np.array(json.loads((Path(__file__).resolve().parents[1] / "configs/obs_std.json").read_text())[args.env_id])

    def make_env(obs_seed=30_000 + args.seed):
        env = gym.make(args.env_id)
        if args.delay or args.act_history or args.obs_history or args.obs_noise or args.model_window:
            env = DelayedObs(env, args.delay, args.act_history, args.obs_history, 10_000 + args.seed if args.history_noise else None, obs_std, obs_seed)
        return env

    env = make_env()
    n_obs, n_act = env.observation_space.shape[0], env.action_space.shape[0]
    n_now = env.unwrapped.observation_space.shape[0]
    n_pi = n_obs if args.pi_input == "view" else n_now
    n_vf = {"view": n_obs, "now": n_now, "filt": n_now, "nowview": n_now + n_obs}[args.vf_input]
    same = args.pi_input == args.vf_input == "view"
    pi, vf, stat = Policy(n_pi, n_act, args.hidden), mlp(n_vf, args.hidden, 1, 1.0), ObsStat(n_pi, args.obs_norm)
    vstat = stat if same else ObsStat(n_vf, args.obs_norm)
    predictor = Predictor(n_now, n_act, args.delay, args.total_timesteps + args.num_steps, seed=args.seed, window=args.model_window, gain=args.model_gain,
                          ema=args.model_ema, direct=args.pi_input == "direct") if args.pi_input != "view" else None
    belief = Belief(args.delay) if args.model_window else None
    for name, net in (("pi", pi.mean), ("vf", vf)):
        hidden_from = args.history_to not in ("both", name)
        if (args.pi_input != "view") if name == "pi" else (args.vf_input in ("now", "filt")):
            continue
        if hidden_from or args.history_init == "zero":
            ignore_last_inputs(net, n_act * args.act_history, forever=hidden_from)
    if args.algo == "ppo":
        opt = torch.optim.Adam([*pi.parameters(), *vf.parameters()], lr=args.learning_rate, eps=args.adam_eps)
    else:
        opt = torch.optim.Adam(pi.parameters(), lr=args.learning_rate, eps=args.adam_eps)
        vf_opt = torch.optim.Adam(vf.parameters(), lr=args.vf_learning_rate, eps=1e-8)
    io = RunIO(args.run_dir, args, "cpu")

    T, beta, step = args.num_steps, args.kl_beta, 0

    def pi_in(ob, info, predict):
        return predict(belief.q[0] if belief else ob[:n_now], info["since"]) if predictor else ob

    def vf_in(ob, info):
        if args.vf_input == "filt":
            return belief.q[-1]
        return ob if args.vf_input == "view" else info["now"] if args.vf_input == "now" else np.concatenate([info["now"], ob])

    ob, info = env.reset(seed=args.seed)
    if belief:
        belief.reset(info["now"])
    new, ep_ret, ep_len = True, 0.0, 0
    while step < args.total_timesteps:
        frac = max(1 - step / args.total_timesteps, 0) if args.anneal else 1.0
        obs, acts = np.zeros((T, n_pi), np.float64), np.zeros((T, n_act), np.float32)
        vobs = obs if same else np.zeros((T, n_vf), np.float64)
        s, s2, end = (np.zeros((T, n_now)), np.zeros((T, n_now)), np.zeros(T, bool)) if predictor else (None,) * 3
        predict = predictor.forward_fn() if predictor else None
        err_pred = err_stale = 0.0
        rews, vals, news = np.zeros(T), np.zeros(T + 1), np.zeros(T + 1)
        act_mean, value, std = np_forward(pi.mean), np_forward(vf), pi.logstd.detach().exp().numpy()
        for t in range(T):
            x = pi_in(ob, info, predict)
            z = stat(x)
            vz = z if same else vstat(vf_in(ob, info))
            a = (act_mean(z) + std * rng.standard_normal(n_act)).astype(np.float32)
            obs[t], acts[t], vals[t], news[t] = x, a, value(vz)[0], new
            if not same:
                vobs[t] = vf_in(ob, info)
            if predictor:
                s[t] = info["now"]
                err_pred += np.square((x - s[t]) / predictor.std).mean() / T
                err_stale += np.square((ob[:n_now] - s[t]) / predictor.std).mean() / T
            ob, rews[t], terminated, truncated, info = env.step(a)
            if predictor:
                s2[t], end[t] = info["now"], terminated or truncated
            if belief:
                belief.step(predict, info["now"], np.clip(a, env.action_space.low, env.action_space.high))
            new, step = terminated or truncated, step + 1
            ep_ret, ep_len = ep_ret + rews[t], ep_len + 1
            if new:
                io.train_episode(step, ep_ret, ep_len)
                ep_ret, ep_len = 0.0, 0
                ob, info = env.reset()
                if belief:
                    belief.reset(info["now"])
        vals[T], news[T] = value(vstat(vf_in(ob, info)))[0], new

        adv, last = np.zeros(T), 0.0
        for t in reversed(range(T)):
            live = 1 - news[t + 1]
            last = rews[t] + args.gamma * vals[t + 1] * live - vals[t] + args.gamma * args.gae_lambda * live * last
            adv[t] = last
        ret = torch.as_tensor(adv + vals[:T], dtype=torch.float32)
        if args.adv_norm == "batch":
            adv = (adv - adv.mean()) / adv.std()
        adv = torch.as_tensor(adv, dtype=torch.float32)

        stat.update(obs)
        obs_t, act_t = torch.as_tensor(stat(obs)), torch.as_tensor(acts)
        if not same:
            vstat.update(vobs)
        vobs_t = obs_t if same else torch.as_tensor(vstat(vobs))
        with torch.no_grad():
            old_mean, old_logstd, old_logp = pi.mean(obs_t), pi.logstd.clone(), pi.logp(obs_t, act_t)
            old_v = vf(vobs_t)[:, 0]

        if args.algo == "ppo":
            opt.param_groups[0]["lr"] = args.learning_rate * frac
            eps = args.clip_coef * frac
            for _ in range(args.update_epochs):
                for mb in minibatches(T, args.minibatch_size, rng):
                    ratio = (pi.logp(obs_t[mb], act_t[mb]) - old_logp[mb]).exp()
                    mb_adv = adv[mb]
                    if args.adv_norm == "minibatch":
                        mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
                    gain = ratio * mb_adv
                    if args.objective == "clip":
                        gain = torch.min(gain, ratio.clamp(1 - eps, 1 + eps) * mb_adv)
                    loss = -gain.mean()
                    if args.objective.startswith("kl"):
                        loss = loss + beta * mean_kl(old_mean[mb], old_logstd, pi.mean(obs_t[mb]), pi.logstd)
                    v = vf(vobs_t[mb])[:, 0]
                    if args.vf_clip:
                        v_clipped = old_v[mb] + (v - old_v[mb]).clamp(-eps, eps)
                        loss = loss + 0.5 * torch.max((v - ret[mb]) ** 2, (v_clipped - ret[mb]) ** 2).mean()
                    else:
                        loss = loss + ((v - ret[mb]) ** 2).mean()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
        else:
            if args.algo == "trpo":
                trpo_step(pi, obs_t, act_t, adv, old_mean, old_logstd, old_logp, args)
            else:
                opt.zero_grad()
                (-(pi.logp(obs_t, act_t) * adv).mean()).backward()
                opt.step()
            for _ in range(args.vf_iters):
                for mb in minibatches(T, args.minibatch_size, rng):
                    vf_opt.zero_grad()
                    ((vf(vobs_t[mb])[:, 0] - ret[mb]) ** 2).mean().backward()
                    vf_opt.step()

        with torch.no_grad():
            kl = mean_kl(old_mean, old_logstd, pi.mean(obs_t), pi.logstd).item()
        if args.algo == "ppo" and args.objective == "kl_adaptive":
            beta = beta / 2 if kl < args.kl_target / 1.5 else beta * 2 if kl > args.kl_target * 1.5 else beta
        if args.algo == "vpg":
            lr = opt.param_groups[0]["lr"]
            opt.param_groups[0]["lr"] = lr / 1.5 if kl > args.desired_kl * 2 else lr * 1.5 if kl < args.desired_kl / 2 else lr
        extra = ""
        if predictor:
            predictor.add(s, np.clip(acts, env.action_space.low, env.action_space.high), s2, end)
            loss = predictor.train(args.model_steps)
            extra = f" model_loss={loss:.4g} err_pred={err_pred:.4g} err_stale={err_stale:.4g}"
        print(f"step={step} kl={kl:.4g} std={pi.logstd.exp().mean().item():.4g} beta={beta:.4g}{extra}", flush=True)
        io.flush()
    torch.save({"pi": pi.state_dict(), "vf": vf.state_dict(), "obs_stat": deepcopy(vars(stat)),
                **({"predictor": predictor.net.state_dict(), "predictor_norm": (predictor.mean, predictor.std, predictor.dstd),
                   "predictor_acting": [p.numpy() for p in predictor.avg] if args.model_ema else [p.detach().numpy() for p in predictor.params]} if predictor else {})}, f"{args.run_dir}/model.pt")
    if args.eval_episodes:
        act_mean, eval_env, rets, lens = np_forward(pi.mean), make_env(40_000 + args.seed), [], []
        predict = predictor.forward_fn() if predictor else None
        for ep in range(args.eval_episodes):
            (ob, info), done, total, n = eval_env.reset(seed=1_000_000 + ep), False, 0.0, 0
            if belief:
                belief.reset(info["now"])
            while not done:
                a = act_mean(stat(pi_in(ob, info, predict))).astype(np.float32)
                ob, rew, terminated, truncated, info = eval_env.step(a)
                if belief:
                    belief.step(predict, info["now"], np.clip(a, env.action_space.low, env.action_space.high))
                total, n, done = total + rew, n + 1, terminated or truncated
            rets.append(total), lens.append(n)
        io.eval_episodes(step, rets, lens)
    io.finish(step)
