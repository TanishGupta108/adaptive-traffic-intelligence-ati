"""Scoring: map an episode's reward to a score strictly inside (0, 1).

Per task, two anchors are measured over 200 seeded episodes (seeds 0-199):
    random    mean reward per step of the random policy     -> score 0.1
    adaptive  mean reward per step of the reference policy  -> score 0.9
Scores in between follow a logistic curve, so an agent that beats the
reference still scores higher (up to 1 - EPS).

Regenerate the anchors after changing the simulator or a scenario:
    python -m ati.grading
"""

import math
import statistics
import sys

from ati.policies import adaptive, make_random
from ati.scenarios import SCENARIOS, TASK_NAMES
from ati.sim import TrafficSim

ANCHORS: dict[str, dict[str, float]] = {
    "steady_flow": {"random": -26.86, "adaptive": -7.93},
    "emergency_response": {"random": -39.5, "adaptive": -12.39},
    "rush_hour": {"random": -42.83, "adaptive": -13.54},
    "incident": {"random": -41.46, "adaptive": -17.72},
}

CALIBRATION_SEEDS = range(200)
LOW_SCORE, HIGH_SCORE = 0.1, 0.9
_K = 2 * math.log(HIGH_SCORE / LOW_SCORE)  # slope that maps the anchors to 0.1 and 0.9
EPS = 1e-6


def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def score_per_step(task: str, avg_step_reward: float) -> float:
    a = ANCHORS[task]
    z = (avg_step_reward - a["random"]) / (a["adaptive"] - a["random"])
    return min(max(_sigmoid(_K * (z - 0.5)), EPS), 1.0 - EPS)


def grade(task: str, total_reward: float, steps: int = 0) -> float:
    """Score for an episode's total reward. `steps` defaults to the task's episode length."""
    steps = steps or SCENARIOS[task].max_steps
    return score_per_step(task, total_reward / steps)


def measure(task: str, policy_factory, seeds=CALIBRATION_SEEDS) -> float:
    """Mean reward per step of a policy over the given seeds."""
    rewards = []
    for seed in seeds:
        sim = TrafficSim(task, seed)
        policy = policy_factory(seed)
        obs = sim.observation()
        while not sim.done:
            obs = sim.step(policy(obs))
        rewards.append(sim.total_reward / sim.step_count)
    return statistics.mean(rewards)


def calibrate() -> dict[str, dict[str, float]]:
    return {
        task: {
            "random": round(measure(task, make_random), 2),
            "adaptive": round(measure(task, lambda seed: adaptive), 2),
        }
        for task in TASK_NAMES
    }


if __name__ == "__main__":
    fresh = calibrate()
    print("ANCHORS = {")
    for task, a in fresh.items():
        print(f'    "{task}": {{"random": {a["random"]}, "adaptive": {a["adaptive"]}}},')
    print("}")
    sys.exit(0 if fresh == ANCHORS else 1)
