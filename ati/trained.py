"""The trained policy: a small neural network run in pure Python (no torch at runtime).

The weights in ati/data/ppo_policy.json are exported by scripts/train_ppo.py
from a Stable-Baselines3 PPO model: an MLP with tanh hidden layers whose
output picks the phase with the higher logit.
"""

import json
import math
from functools import lru_cache
from pathlib import Path

from ati.features import FEATURE_SIZE, encode

WEIGHTS_PATH = Path(__file__).parent / "data" / "ppo_policy.json"


@lru_cache(maxsize=1)
def _load():
    data = json.loads(WEIGHTS_PATH.read_text(encoding="utf-8"))
    if data["feature_size"] != FEATURE_SIZE:
        raise RuntimeError(
            f"{WEIGHTS_PATH.name} expects {data['feature_size']} features but the encoder makes "
            f"{FEATURE_SIZE}; retrain with scripts/train_ppo.py"
        )
    return data["layers"]


def _dense(x: list[float], layer: dict) -> list[float]:
    rows = zip(layer["weight"], layer["bias"], strict=True)
    return [sum(w * v for w, v in zip(row, x, strict=True)) + b for row, b in rows]


def available() -> bool:
    return WEIGHTS_PATH.exists()


def trained(obs: dict) -> int:
    """Phase chosen by the trained network (deterministic)."""
    layers = _load()
    x = encode(obs)
    for layer in layers[:-1]:
        x = [math.tanh(v) for v in _dense(x, layer)]
    logits = _dense(x, layers[-1])
    return 0 if logits[0] >= logits[1] else 1
