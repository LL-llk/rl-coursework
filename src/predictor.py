from collections import deque

import numpy as np
import torch
import torch.nn as nn


class Belief:

    def __init__(self, k):
        self.q = deque(maxlen=k + 1)

    def reset(self, o):
        self.q.clear(), self.q.append(np.asarray(o, np.float64))

    def step(self, predict, o, action):
        self.q.append(predict.correct(self.q[-1], o, action))


class Predictor:
    def __init__(self, n_obs, n_act, k, capacity, hidden=128, lr=1e-3, batch=256, seed=0, window=0, gain="full", ema=0.0, direct=False):
        assert not (direct and window) and gain in ("full", "diag")
        self.window, self.ema, self.direct, self.updates = window, ema, direct, 0
        k = max(k, 1)
        self.k, self.batch, self.rng, self.n, self.trained = k, batch, np.random.default_rng(20_000 + seed), 0, False
        self.s, self.s2 = np.zeros((capacity, n_obs), np.float32), np.zeros((capacity, n_obs), np.float32)
        self.a, self.end = np.zeros((capacity, n_act), np.float32), np.zeros(capacity, bool)
        self.net = nn.Sequential(nn.Linear(n_obs + n_act, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, n_obs))
        if direct:
            layers = [nn.Linear(n_obs + k * n_act, 256), nn.Tanh(), nn.Linear(256, 256), nn.Tanh(), nn.Linear(256, 256), nn.Tanh(), nn.Linear(256, n_obs)]
            self.net = nn.Sequential(*layers)
        nn.init.zeros_(self.net[-1].weight), nn.init.zeros_(self.net[-1].bias)
        self.gain = nn.Parameter(torch.eye(n_obs) * 0.9 if gain == "full" else torch.full((n_obs,), 0.9)) if window else None
        self.params = [*self.net.parameters(), *([self.gain] if window else [])]
        self.avg = [p.detach().clone() for p in self.params]
        self.opt = torch.optim.Adam(self.params, lr=lr)
        self.mean, self.std, self.dstd = np.zeros(n_obs, np.float32), np.ones(n_obs, np.float32), np.ones(n_obs, np.float32)

    def add(self, s, a, s2, end):
        i = slice(self.n, self.n + len(s))
        self.s[i], self.a[i], self.s2[i], self.end[i] = s, a, s2, end
        self.n += len(s)

    def train(self, steps):
        s, s2 = self.s[: self.n], self.s2[: self.n]
        self.mean, self.std = s.mean(0), np.maximum(s.std(0), 1e-3)
        self.dstd = np.maximum((s2 - s).std(0), 1e-3)
        mean, std, dstd = map(torch.as_tensor, (self.mean, self.std, self.dstd))
        if self.direct and self.n > self.k:
            d = s2[self.k - 1 :] - s[: self.n - self.k + 1]
            inside = ~np.any([self.end[j : self.n - self.k + 1 + j] for j in range(self.k - 1)], 0) if self.k > 1 else np.ones(len(d), bool)
            self.change = torch.as_tensor(np.maximum(d[inside].std(0), 1e-3))
        total, n_steps = 0.0, self.window + self.k
        if self.n < n_steps:
            return float("nan")
        for _ in range(steps):
            i = self.rng.integers(0, self.n - n_steps + 1, self.batch)
            x, live, loss = torch.as_tensor(self.s[i]), torch.ones(self.batch), 0.0
            if self.direct:
                loss = self._direct_loss(i, x, mean, std)
            for j in range(0 if self.direct else n_steps):
                x = x + dstd * self.net(torch.cat([(x - mean) / std, torch.as_tensor(self.a[i + j])], 1))
                o = torch.as_tensor(self.s2[i + j])
                err = ((x - o) / dstd).square().clamp(max=100).mean(1)
                loss = loss + (live * err).sum() / live.sum().clamp(min=1) / n_steps
                live = live * torch.as_tensor(~self.end[i + j])
                if j < self.window:
                    z = (o - x) / std
                    x = x + std * (z @ self.gain.T if self.gain.dim() == 2 else z * self.gain)
            self.opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.params, 10.0)
            self.opt.step()
            self.updates += 1
            if self.ema:
                torch._foreach_lerp_(self.avg, [p.detach() for p in self.params], 1 - min(self.ema, (1 + self.updates) / (10 + self.updates)))
            total += loss.item()
        self.trained = True
        return total / steps

    def _direct_loss(self, i, x, mean, std):
        ends = np.stack([self.end[i + j] for j in range(self.k)], 1)
        ok = ~ends[:, :-1].any(1)
        m = np.where(self.rng.random(len(i)) < 0.1, self.rng.integers(1, self.k + 1, len(i)), self.k)
        acts = np.stack([self.a[i + j] for j in range(self.k)], 1)
        padded, target = np.zeros_like(acts), np.zeros_like(self.s2[i])
        for n in np.unique(m):
            q = m == n
            padded[q, self.k - n :], target[q] = acts[q, :n], self.s2[i[q] + n - 1]
        out = x + self.change * self.net(torch.cat([(x - mean) / std, torch.as_tensor(padded.reshape(len(i), -1))], 1))
        err = ((out - torch.as_tensor(target)) / self.change).square().clamp(max=100).mean(1)
        ok = torch.as_tensor(ok, dtype=torch.float32)
        return (ok * err).sum() / ok.sum().clamp(min=1)

    def forward_fn(self):
        if not self.trained:
            f = lambda ob, acts: np.asarray(ob, np.float64)
            f.correct = lambda x, o, a: np.asarray(o, np.float64)
            return f
        w = [p.detach().numpy().copy() for p in (self.avg if self.ema else self.params)]
        mean, std, dstd = self.mean, self.std, self.dstd
        if self.direct:
            change, n_act, k = self.change.numpy(), self.a.shape[1], self.k

            def direct(ob, acts):
                x, padded = np.asarray(ob, np.float32), np.zeros((k, n_act), np.float32)
                if len(acts) == 0:
                    return x.astype(np.float64)
                padded[k - len(acts) :] = acts
                h = np.concatenate([(x - mean) / std, padded.reshape(-1)]).astype(np.float32)
                for b in (0, 2, 4):
                    h = np.tanh(w[b] @ h + w[b + 1])
                return (x + change * (w[6] @ h + w[7])).astype(np.float64)

            return direct
        silu = lambda x: x / (1 + np.exp(-np.clip(x, -50, 50)))

        def f(ob, acts):
            x = np.asarray(ob, np.float32)
            for a in acts:
                h = np.concatenate([(x - mean) / std, a]).astype(np.float32)
                x = x + dstd * (w[4] @ silu(w[2] @ silu(w[0] @ h + w[1]) + w[3]) + w[5])
            return x.astype(np.float64)

        def correct(x, o, a):
            x = f(x, [a])
            z = (np.asarray(o, np.float64) - x) / std
            return x + std * (w[6] @ z if w[6].ndim == 2 else w[6] * z)

        f.correct = correct
        return f
