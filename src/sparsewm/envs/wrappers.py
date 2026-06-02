from __future__ import annotations

from collections import deque

import numpy as np


class MaxLast2FrameSkipWrapper:
    """Small Atari frame-skip wrapper compatible with gymnasium envs."""

    def __init__(self, env, skip: int = 4):
        assert skip > 0
        self.env = env
        self.skip = skip
        self.action_space = env.action_space
        self.observation_space = env.observation_space

    def reset(self, **kwargs):
        return self.env.reset(**kwargs)

    def step(self, action):
        total_reward = 0.0
        obs_buffer: deque[np.ndarray] = deque(maxlen=2)
        terminated = truncated = False
        info = {}
        obs = None
        for _ in range(self.skip):
            obs, reward, terminated, truncated, info = self.env.step(action)
            obs_buffer.append(obs)
            total_reward += float(reward)
            if terminated or truncated:
                break
        assert obs is not None
        if len(obs_buffer) == 2:
            obs = np.maximum(obs_buffer[0], obs_buffer[1])
        return obs, total_reward, terminated, truncated, info

    def __getattr__(self, name):
        return getattr(self.env, name)
