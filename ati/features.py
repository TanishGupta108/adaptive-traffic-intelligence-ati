"""Turn an observation dict into a fixed-length vector of floats.

Shared by the Gymnasium wrapper (training) and the trained policy (runtime),
so the two always see the same inputs.
"""

from ati.scenarios import TASK_NAMES

FEATURE_SIZE = 4 + 1 + 1 + 4 + 4 + 1 + 1 + 4 + len(TASK_NAMES)


def encode(obs: dict) -> list[float]:
    cap = obs["queue_cap"]
    lane = obs["emergency_lane"]
    features = [q / cap for q in obs["queues"]]
    features.append(float(obs["signal"]))
    features.append(min(obs["phase_time"], 20) / 20)
    features.extend(min(r, 30) / 30 for r in obs["red_time"])
    features.extend(1.0 if lane == i else 0.0 for i in range(4))
    features.append(min(obs["emergency_wait"], 10) / 10)
    features.append(obs["step"] / obs["max_steps"])
    features.extend(c / 2 for c in obs["capacity"])
    features.extend(1.0 if obs["task"] == t else 0.0 for t in TASK_NAMES)
    assert len(features) == FEATURE_SIZE
    return features
