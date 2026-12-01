"""Gymnasium wrapper, for training with Stable-Baselines3 and similar libraries.

    pip install -e ".[train]"

    from ati.gym_env import TrafficGymEnv
    env = TrafficGymEnv()                  # a random task each episode
    env = TrafficGymEnv(task="rush_hour")  # or one fixed task

Observation: a float vector from ati.features.encode. Action: 0 or 1, the
phase to make green. Reward: the simulator's reward divided by REWARD_SCALE.
"""

import random

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from ati.features import FEATURE_SIZE, encode
from ati.scenarios import TASK_NAMES
from ati.sim import TrafficSim

REWARD_SCALE = 50.0


class TrafficGymEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, task: str | None = None):
        super().__init__()
        self.task = task
        self.observation_space = spaces.Box(0.0, 1.0, shape=(FEATURE_SIZE,), dtype=np.float32)
        self.action_space = spaces.Discrete(2)
        self._task_rng = random.Random()
        self.sim = TrafficSim(task or TASK_NAMES[0])

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if seed is not None:
            self._task_rng.seed(seed)
        task = self.task or self._task_rng.choice(TASK_NAMES)
        obs = self.sim.reset(task=task, seed=int(self.np_random.integers(2**31)))
        return np.asarray(encode(obs), dtype=np.float32), {}

    def step(self, action):
        obs = self.sim.step(int(action))
        reward = self.sim.last_reward / REWARD_SCALE
        return np.asarray(encode(obs), dtype=np.float32), reward, self.sim.done, False, self.sim.stats()
