"""Pure-Python intersection simulator (no OpenEnv dependency).

One intersection, four approaches (N, S, E, W), two signal phases:
phase 0 = north-south green, phase 1 = east-west green.

Each step the agent chooses which phase should be green:
- Same phase as now: each green lane discharges up to its capacity (2 cars,
  or fewer during a scenario's incident).
- Other phase: this step is an all-red transition and nothing moves.
Then new cars arrive, queues are capped at the scenario's queue_cap (extra
cars are turned away), and an emergency vehicle may appear.

Reward per step (never positive):
    -(cars queued)
    - EMERGENCY_PENALTY if an emergency vehicle had to wait this step
    - OVERFLOW_PENALTY for each car turned away
"""

import random

from ati.scenarios import DEFAULT_TASK, Scenario, get_scenario

LANES = ("N", "S", "E", "W")
PHASE_LANES = {0: (0, 1), 1: (2, 3)}
MAX_ARRIVALS = 4
EMERGENCY_PENALTY = 20.0
OVERFLOW_PENALTY = 5.0


def lane_phase(lane: int) -> int:
    """Phase that gives the lane a green light."""
    return 0 if lane in PHASE_LANES[0] else 1


class EpisodeFinishedError(RuntimeError):
    """Raised when step() is called after the episode has ended."""


class TrafficSim:
    def __init__(self, task: str = DEFAULT_TASK, seed: int | None = None):
        self.scenario: Scenario = get_scenario(task)
        self.reset(seed=seed)

    def reset(self, task: str | None = None, seed: int | None = None) -> dict:
        if task is not None:
            self.scenario = get_scenario(task)
        self.seed = seed
        self.rng = random.Random(seed)

        sc = self.scenario
        self.queues: list[int] = [self.rng.randint(0, sc.initial_queue_max) for _ in LANES]
        self.signal = 0
        self.phase_time = 1
        self.red_time = [0, 0, 0, 0]
        self.emergency_lane = -1
        self.emergency_wait = 0
        self.step_count = 0
        self.done = False

        # Events from the most recent step
        self.last_reward = 0.0
        self.last_passed = 0
        self.last_arrived = 0
        self.last_overflow = 0
        self.last_switched = False
        self.last_emergency_cleared = False

        # Episode totals
        self.total_reward = 0.0
        self.total_passed = 0
        self.total_overflow = 0
        self.emergencies_seen = 0
        self.emergencies_cleared = 0
        self.emergency_wait_total = 0
        self.max_red_time = 0
        return self.observation()

    def step(self, phase: int) -> dict:
        if self.done:
            raise EpisodeFinishedError("Episode has finished; call reset() first.")
        if phase not in (0, 1):
            raise ValueError(f"Invalid phase {phase!r}; expected 0 (NS green) or 1 (EW green).")

        sc = self.scenario
        self.step_count += 1
        switched = phase != self.signal

        # 1. Signal change or discharge
        passed = 0
        if switched:
            self.signal = phase
            self.phase_time = 0  # all-red transition
        else:
            self.phase_time += 1
            capacity = sc.capacity(self.step_count)
            for i in PHASE_LANES[self.signal]:
                moved = min(self.queues[i], capacity[i])
                self.queues[i] -= moved
                passed += moved

        # 2. A waiting emergency vehicle passes on a non-transition green step
        emergency_waited = False
        emergency_cleared = False
        if self.emergency_lane >= 0:
            if not switched and lane_phase(self.emergency_lane) == self.signal:
                self.emergency_lane = -1
                self.emergency_wait = 0
                self.emergencies_cleared += 1
                emergency_cleared = True
            else:
                self.emergency_wait += 1
                self.emergency_wait_total += 1
                emergency_waited = True

        # 3. Arrivals (binomial with the scenario's mean), capped queues
        arrived = overflow = 0
        probs = [rate / MAX_ARRIVALS for rate in sc.rates(self.step_count)]
        for i in range(4):
            n = sum(self.rng.random() < probs[i] for _ in range(MAX_ARRIVALS))
            accepted = min(n, sc.queue_cap - self.queues[i])
            self.queues[i] += accepted
            arrived += accepted
            overflow += n - accepted

        # 4. Red time: consecutive steps a non-empty lane has waited without moving
        green = () if switched else PHASE_LANES[self.signal]
        for i in range(4):
            self.red_time[i] = 0 if (i in green or self.queues[i] == 0) else self.red_time[i] + 1
        self.max_red_time = max(self.max_red_time, *self.red_time)

        # 5. Maybe a new emergency vehicle
        if self.emergency_lane < 0 and sc.emergency_prob and self.rng.random() < sc.emergency_prob:
            self.emergency_lane = self.rng.randrange(4)
            self.emergency_wait = 0
            self.emergencies_seen += 1

        reward = -float(sum(self.queues))
        if emergency_waited:
            reward -= EMERGENCY_PENALTY
        reward -= OVERFLOW_PENALTY * overflow

        self.last_reward = reward
        self.last_passed, self.last_arrived, self.last_overflow = passed, arrived, overflow
        self.last_switched, self.last_emergency_cleared = switched, emergency_cleared
        self.total_reward += reward
        self.total_passed += passed
        self.total_overflow += overflow
        self.done = self.step_count >= sc.max_steps
        return self.observation()

    def observation(self) -> dict:
        return {
            "task": self.scenario.name,
            "queues": list(self.queues),
            "signal": self.signal,
            "phase_time": self.phase_time,
            "red_time": list(self.red_time),
            "emergency_lane": self.emergency_lane,
            "emergency_wait": self.emergency_wait,
            "step": self.step_count,
            "max_steps": self.scenario.max_steps,
            "queue_cap": self.scenario.queue_cap,
            "capacity": list(self.scenario.capacity(self.step_count + 1)),
            "passed": self.last_passed,
            "arrived": self.last_arrived,
            "overflow": self.last_overflow,
            "switched": self.last_switched,
            "emergency_cleared": self.last_emergency_cleared,
        }

    def stats(self) -> dict:
        return {
            "task": self.scenario.name,
            "seed": self.seed,
            "step_count": self.step_count,
            "done": self.done,
            "total_reward": self.total_reward,
            "total_passed": self.total_passed,
            "total_overflow": self.total_overflow,
            "emergencies_seen": self.emergencies_seen,
            "emergencies_cleared": self.emergencies_cleared,
            "emergency_wait_total": self.emergency_wait_total,
            "max_red_time": self.max_red_time,
        }
