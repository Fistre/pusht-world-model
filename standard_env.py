"""Official random-reset PushT with RGB observations and the relative32 action interface."""
from importlib.metadata import version
import operator

import gymnasium as gym
import gym_pusht  # registers the official task
import numpy as np

ENV_ID = "gym_pusht/PushT-v0"
TRAIN_SEED = 125011
WARM_SEED = 31_000_000
ONLINE_SEED = 32_000_000
FIXED_SEED = 41_000_000
FRESH_BASE = 42_000_000
SIDE = 224
HORIZON = 300
ACTION_PROTOCOL = "relative32_v1"


class StandardEnv:
    def __init__(self):
        if version("gym-pusht") != "0.1.8" or gym.spec(ENV_ID).max_episode_steps != HORIZON:
            raise RuntimeError("expected gym-pusht 0.1.8 with the registered 300-step TimeLimit")
        self._env = gym.make(ENV_ID, obs_type="pixels", render_mode="rgb_array",
                             observation_width=SIDE, observation_height=SIDE)
        self._active = False

    def reset(self, seed):
        frame, info = self._env.reset(seed=operator.index(seed))
        self._active = True
        # Upstream reset supplies no coverage and does not terminate an episode.
        return frame, {"coverage": float(self._env.unwrapped._get_coverage()),
                       "is_success": bool(info["is_success"])}

    def step(self, normalized_xy):
        if not self._active:
            raise RuntimeError("reset before stepping a new episode")
        action = np.asarray(normalized_xy)
        if action.shape != (2,) or action.dtype.kind not in "fiu" or not np.isfinite(action).all():
            raise ValueError("expected two finite displacement coordinates")
        # The center is private to the action adapter. Physics may carry it outside the image.
        center = np.array(self._env.unwrapped.agent.position)
        target = np.clip(center + 32 * np.clip(action.astype(np.float64), -1, 1), 0, 512)
        frame, reward, terminated, truncated, info = self._env.step(target)
        self._active = not (terminated or truncated)
        return (frame, float(reward), bool(terminated), bool(truncated),
                {"coverage": float(info["coverage"]), "is_success": bool(info["is_success"])})

    def close(self):
        self._env.close()
        self._active = False
