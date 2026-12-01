"""Train a PPO agent on all four tasks and export it for ati/trained.py.

    pip install -e ".[train]"
    python scripts/train_ppo.py --steps 2000000

Writes ati/data/ppo_policy.json (the network as plain JSON weights) and
prints the agent's mean score per task on the benchmark seeds.
"""

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.env_util import make_vec_env  # noqa: E402

from ati.features import FEATURE_SIZE, encode  # noqa: E402
from ati.grading import grade  # noqa: E402
from ati.gym_env import TrafficGymEnv  # noqa: E402
from ati.scenarios import TASK_NAMES  # noqa: E402
from ati.sim import TrafficSim  # noqa: E402

OUT = ROOT / "ati" / "data" / "ppo_policy.json"


def export(model: PPO) -> None:
    """Save the deterministic policy path (policy MLP + action head) as JSON."""
    policy = model.policy
    linears = [m for m in policy.mlp_extractor.policy_net if isinstance(m, torch.nn.Linear)]
    linears.append(policy.action_net)
    layers = [
        {"weight": layer.weight.detach().cpu().tolist(), "bias": layer.bias.detach().cpu().tolist()}
        for layer in linears
    ]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"feature_size": FEATURE_SIZE, "activation": "tanh", "layers": layers}), encoding="utf-8")


def evaluate(model: PPO, episodes: int) -> None:
    for task in TASK_NAMES:
        scores = []
        for seed in range(1000, 1000 + episodes):
            sim = TrafficSim(task, seed)
            obs = sim.observation()
            while not sim.done:
                action, _ = model.predict(encode(obs), deterministic=True)
                obs = sim.step(int(action))
            scores.append(grade(task, sim.total_reward))
        print(f"{task:20} mean score {statistics.mean(scores):.3f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=2_000_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval-episodes", type=int, default=100)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    env = make_vec_env(TrafficGymEnv, n_envs=8, seed=args.seed)
    model = PPO(
        "MlpPolicy",
        env,
        n_steps=480,
        batch_size=960,
        n_epochs=10,
        gamma=0.98,
        gae_lambda=0.95,
        learning_rate=3e-4,
        ent_coef=0.01,
        policy_kwargs={"net_arch": {"pi": [64, 64], "vf": [64, 64]}, "activation_fn": torch.nn.Tanh},
        seed=args.seed,
        verbose=0,
    )
    model.learn(total_timesteps=args.steps, progress_bar=False)
    export(model)
    print(f"wrote {OUT.relative_to(ROOT)}")
    evaluate(model, args.eval_episodes)


if __name__ == "__main__":
    main()
