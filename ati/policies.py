"""Built-in policies. Each one maps an observation dict to the phase that should be green.

They read only the observation (never simulator internals), so they work the
same in-process, over HTTP, or over the WebSocket.
"""

import random
from collections.abc import Callable

from ati.sim import lane_phase

Policy = Callable[[dict], int]

FIXED_CYCLE = 8  # steps per phase for the fixed-timer baseline
# Adaptive thresholds, tuned by grid search over all three scenarios (120 seeds each)
MIN_GREEN = 2  # hold a new green at least this long
SWITCH_MARGIN = 6  # switch when the other direction has this many more cars
MAX_RED = 10  # never let a non-empty lane wait longer than this


def make_random(seed: int | None = None) -> Policy:
    rng = random.Random(seed)
    return lambda obs: rng.randint(0, 1)


def fixed_timer(obs: dict) -> int:
    """A conventional timer: each phase gets FIXED_CYCLE steps, regardless of traffic."""
    return (obs["step"] // FIXED_CYCLE) % 2


def adaptive(obs: dict) -> int:
    """Reference policy: emergency first, then queue pressure with anti-starvation."""
    signal = obs["signal"]
    if obs["emergency_lane"] >= 0:
        return lane_phase(obs["emergency_lane"])
    if obs["phase_time"] < MIN_GREEN:
        return signal

    q, red = obs["queues"], obs["red_time"]
    current = q[0] + q[1] if signal == 0 else q[2] + q[3]
    other = q[2] + q[3] if signal == 0 else q[0] + q[1]
    other_red = max(red[2], red[3]) if signal == 0 else max(red[0], red[1])

    if other == 0:
        return signal
    if current == 0 or other >= current + SWITCH_MARGIN or other_red >= MAX_RED:
        return 1 - signal
    return signal


POLICY_DESCRIPTIONS = {
    "random": "Picks a phase at random every step.",
    "fixed_timer": f"Conventional timer: {FIXED_CYCLE} steps per phase, ignoring traffic.",
    "adaptive": "Reference policy: serve emergencies first, then the busier direction, without starving anyone.",
    "trained": "A PPO agent trained on all four tasks (scripts/train_ppo.py), run as a small neural network.",
}


def get_policy(name: str, seed: int | None = None) -> Policy:
    if name == "random":
        return make_random(seed)
    if name == "fixed_timer":
        return fixed_timer
    if name == "adaptive":
        return adaptive
    if name == "trained":
        from ati.trained import trained

        return trained
    raise ValueError(f"Unknown policy {name!r}; expected one of {list(POLICY_DESCRIPTIONS)}")
