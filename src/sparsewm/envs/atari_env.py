from __future__ import annotations

import numpy as np

from sparsewm.envs.wrappers import MaxLast2FrameSkipWrapper


def make_atari_env(
    env_id: str = "ALE/Pong-v5",
    image_size: int = 224,
    seed: int = 1,
    frame_skip: int = 4,
    full_action_space: bool = False,
):
    import gymnasium as gym

    try:
        import ale_py
        if hasattr(gym, "register_envs"):
            gym.register_envs(ale_py)
    except Exception:
        pass

    env = gym.make(env_id, full_action_space=full_action_space, render_mode="rgb_array", frameskip=1)
    env.action_space.seed(seed)
    env = MaxLast2FrameSkipWrapper(env, skip=frame_skip)
    env = gym.wrappers.ResizeObservation(env, shape=(image_size, image_size))
    return env


def ensure_rgb(obs: np.ndarray) -> np.ndarray:
    assert obs.ndim in (2, 3), f"expected image observation, got {obs.shape}"
    if obs.ndim == 2:
        obs = np.repeat(obs[..., None], 3, axis=-1)
    if obs.shape[-1] == 4:
        obs = obs[..., :3]
    assert obs.shape[-1] == 3, f"expected RGB image, got {obs.shape}"
    return obs.astype(np.uint8, copy=False)
