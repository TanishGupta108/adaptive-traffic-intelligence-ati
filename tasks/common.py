from typing import Callable, Dict, Optional

from ati.policies import adaptive
from ati.sim import TrafficSim


def run_task(task: str, policy: Optional[Callable[[Dict], int]] = None, seed: Optional[int] = None) -> float:
    """Play one episode of `task` and return its total reward.

    `policy` maps an observation dict to a phase (0 or 1); it defaults to the
    adaptive reference policy. Grade the result with tasks.graders.
    """
    policy = policy or adaptive
    sim = TrafficSim(task, seed)
    obs = sim.observation()
    while not sim.done:
        obs = sim.step(policy(obs))
    return sim.total_reward
