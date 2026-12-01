"""Run every task once and print [START] / [STEP] / [END] lines with scores in (0, 1).

The smart policy asks an LLM for each action when API_BASE_URL is set, and
falls back to the adaptive reference policy when no LLM is configured or a
call fails or returns something unusable.

Environment variables:
    API_BASE_URL   OpenAI-compatible endpoint (enables the LLM)
    API_KEY        key for that endpoint (HF_TOKEN is used if API_KEY is unset)
    MODEL_NAME     model name (default gpt-4o-mini)
    LLM_TIMEOUT    seconds per LLM call (default 10)
"""

import argparse
import os
import re
import sys

from ati.grading import grade, score_per_step
from ati.policies import adaptive
from ati.scenarios import SCENARIOS, TASK_NAMES
from ati.sim import EMERGENCY_PENALTY, OVERFLOW_PENALTY, TrafficSim

try:
    from openai import OpenAI
except ImportError:  # the LLM is optional
    OpenAI = None  # type: ignore[assignment,misc]

LANE_NAMES = ("north", "south", "east", "west")

SYSTEM_PROMPT = f"""You control the traffic light at a 4-way intersection.
Phase 0 gives north and south a green light; phase 1 gives east and west a green light.
Each step you choose the phase. Keeping the same phase lets up to 2 cars per green lane through.
Changing phase costs one all-red step in which nothing moves, so avoid switching back and forth.
Each step costs 1 point per queued car, {EMERGENCY_PENALTY:g} points while an emergency vehicle waits
(it passes on the first green step for its lane), and {OVERFLOW_PENALTY:g} points per car turned away
when a lane is full. Reply with a single digit: 0 or 1."""


class LLMPolicy:
    def __init__(self, client, model: str, timeout: float):
        self.client = client
        self.model = model
        self.timeout = timeout
        self.calls = 0
        self.fallbacks = 0

    @staticmethod
    def describe(obs: dict) -> str:
        lanes = ", ".join(
            f"{name} {q} cars (waiting {r} steps)"
            for name, q, r in zip(LANE_NAMES, obs["queues"], obs["red_time"], strict=True)
        )
        green = "north-south" if obs["signal"] == 0 else "east-west"
        phase = "all-red transition" if obs["phase_time"] == 0 else f"green for {obs['phase_time']} steps"
        if obs["emergency_lane"] >= 0:
            emergency = (
                f"an emergency vehicle is waiting on the {LANE_NAMES[obs['emergency_lane']]} approach "
                f"(for {obs['emergency_wait']} steps)"
            )
        else:
            emergency = "no emergency vehicle"
        return (
            f"Step {obs['step']} of {obs['max_steps']}. Current phase: {green}, {phase}. "
            f"Queues (max {obs['queue_cap']} per lane): {lanes}. There is {emergency}."
        )

    def __call__(self, obs: dict) -> int:
        self.calls += 1
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": self.describe(obs)},
                ],
                max_tokens=5,
                temperature=0.0,
                timeout=self.timeout,
            )
            text = response.choices[0].message.content or ""
            match = re.search(r"[01]", text)
            if match:
                return int(match.group())
            print(f"LLM reply {text!r} has no 0 or 1; using the adaptive policy", file=sys.stderr, flush=True)
        except Exception as exc:
            reason = f"{type(exc).__name__}: {exc}"
            print(f"LLM call failed ({reason}); using the adaptive policy", file=sys.stderr, flush=True)
        self.fallbacks += 1
        return adaptive(obs)


def build_policy() -> tuple:
    """Return (policy, label): the LLM policy when configured, else the adaptive one."""
    api_base = os.environ.get("API_BASE_URL", "")
    if not (api_base and OpenAI is not None):
        return adaptive, "adaptive"
    api_key = os.environ.get("API_KEY") or os.environ.get("HF_TOKEN") or "sk-placeholder"
    client = OpenAI(base_url=api_base, api_key=api_key, max_retries=0)
    model = os.environ.get("MODEL_NAME", "gpt-4o-mini")
    timeout = float(os.environ.get("LLM_TIMEOUT", "10"))
    return LLMPolicy(client, model, timeout), f"llm:{model}"


def run_task(task: str, policy, seed: int | None = None) -> float:
    sim = TrafficSim(task, seed)
    obs = sim.observation()
    print(f"[START] task={task}", flush=True)
    while not sim.done:
        try:
            obs = sim.step(policy(obs))
        except Exception as exc:
            print(f"Step {sim.step_count + 1} failed: {exc}", file=sys.stderr, flush=True)
            break
        print(f"[STEP] step={sim.step_count} reward={score_per_step(task, sim.last_reward):.6f}", flush=True)
    score = round(grade(task, sim.total_reward, max(sim.step_count, 1)), 6)
    print(f"[END] task={task} score={score} steps={sim.step_count}", flush=True)
    return score


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run the ATI tasks with the smart policy.")
    parser.add_argument("--task", choices=TASK_NAMES, action="append", help="task to run (repeatable; default: all)")
    parser.add_argument("--seed", type=int, default=None, help="seed for every task (default: random)")
    args = parser.parse_args(argv)

    policy, label = build_policy()
    print(f"policy: {label}", file=sys.stderr, flush=True)
    for task in args.task or list(SCENARIOS):
        run_task(task, policy, args.seed)
    if isinstance(policy, LLMPolicy) and policy.fallbacks:
        print(f"LLM fallbacks: {policy.fallbacks} of {policy.calls} calls", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
