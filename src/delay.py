from collections import deque

import gymnasium as gym
import numpy as np


class DelayedObs(gym.Wrapper):
    def __init__(self, env, delay=0, act_history=0, obs_history=0, noise_seed=None, obs_std=None, obs_seed=0):
        super().__init__(env)
        self.delay, self.n_act_hist, self.n_obs_hist = delay, act_history, obs_history
        self.noise = None if noise_seed is None else np.random.default_rng(noise_seed)
        self.obs_std, self.obs_rng = obs_std, np.random.default_rng(obs_seed)
        self.low, self.high = env.action_space.low, env.action_space.high
        n = env.observation_space.shape[0] * (1 + obs_history) + env.action_space.shape[0] * act_history
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (n,), np.float64)
        self.obs_buf = deque(maxlen=delay + obs_history + 1)
        self.act_buf = deque(maxlen=act_history)
        self.since = deque(maxlen=delay)

    def _sense(self, ob):
        return ob if self.obs_std is None else ob + self.obs_std * self.obs_rng.standard_normal(ob.shape)

    def _view(self):
        return np.concatenate([*list(self.obs_buf)[self.delay :], *self.act_buf])

    def reset(self, **kwargs):
        ob, info = self.env.reset(**kwargs)
        ob = self._sense(ob)
        self.obs_buf.extend([ob] * self.obs_buf.maxlen)
        self.act_buf.extend([np.zeros_like(self.low)] * self.n_act_hist)
        self.since.clear()
        return self._view(), {**info, "now": ob, "since": list(self.since)}

    def step(self, action):
        ob, reward, terminated, truncated, info = self.env.step(action)
        ob = self._sense(ob)
        self.obs_buf.appendleft(ob)
        entry = action if self.noise is None else self.noise.standard_normal(self.low.shape)
        self.act_buf.appendleft(np.clip(entry, self.low, self.high))
        self.since.append(np.clip(action, self.low, self.high))
        return self._view(), reward, terminated, truncated, {**info, "now": ob, "since": list(self.since)}
