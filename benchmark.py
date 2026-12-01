"""Benchmark the built-in policies (and optionally the LLM) on every task.

    python benchmark.py                   # 100 episodes per task, seeds 1000-1099
    python benchmark.py --episodes 20 --llm

Seeds start at 1000 so the benchmark doesn't reuse the grader's calibration
seeds (0-199). Output is a Markdown table you can paste into the README.
"""

import argparse
import statistics

from ati.grading import grade
from ati.policies import adaptive, fixed_timer, make_random
from ati.scenarios import SCENARIOS
from ati.sim import TrafficSim
from ati.trained import trained

FIRST_SEED = 1000


def evaluate(task, policy_factory, episodes):
    rows = []
    for seed in range(FIRST_SEED, FIRST_SEED + episodes):
        sim = TrafficSim(task, seed)
        policy = policy_factory(seed)
        obs = sim.observation()
        while not sim.done:
            obs = sim.step(policy(obs))
        s = sim.stats()
        s["score"] = grade(task, sim.total_reward)
        rows.append(s)

    def mean(key):
        return statistics.mean(r[key] for r in rows)

    seen = sum(r["emergencies_seen"] for r in rows)
    return {
        "score": mean("score"),
        "reward_per_step": mean("total_reward") / SCENARIOS[task].max_steps,
        "passed": mean("total_passed"),
        "overflow": mean("total_overflow"),
        "emergency_wait": mean("emergency_wait_total") / max(seen / len(rows), 1e-9) if seen else None,
        "max_red": mean("max_red_time"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--llm", action="store_true", help="also benchmark the LLM policy (needs API_BASE_URL)")
    args = parser.parse_args()

    policies = {
        "random": make_random,
        "fixed_timer": lambda seed: fixed_timer,
        "adaptive": lambda seed: adaptive,
        "trained": lambda seed: trained,
    }
    if args.llm:
        from inference import LLMPolicy, build_policy

        llm, label = build_policy()
        if not isinstance(llm, LLMPolicy):
            parser.error("--llm needs API_BASE_URL (and usually API_KEY) to be set")
        policies[label] = lambda seed: llm

    print("| Task | Policy | Score | Reward/step | Cars through | Turned away | Wait per emergency | Longest red |")
    print("|---|---|--:|--:|--:|--:|--:|--:|")
    for task in SCENARIOS:
        for name, factory in policies.items():
            r = evaluate(task, factory, args.episodes)
            wait = "n/a" if r["emergency_wait"] is None else f"{r['emergency_wait']:.1f} steps"
            print(
                f"| {task} | {name} | {r['score']:.3f} | {r['reward_per_step']:.1f} | {r['passed']:.0f} "
                f"| {r['overflow']:.1f} | {wait} | {r['max_red']:.1f} steps |"
            )


if __name__ == "__main__":
    main()
