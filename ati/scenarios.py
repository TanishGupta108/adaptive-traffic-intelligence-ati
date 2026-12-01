"""Scenario definitions. Each scenario is one task with its own traffic pattern."""
from dataclasses import dataclass
from typing import Dict, List, Tuple

Rates = Tuple[float, float, float, float]  # mean arrivals per step for lanes N, S, E, W
Segment = Tuple[int, int, Rates]           # (first_step, last_step, rates)


@dataclass(frozen=True)
class Scenario:
    name: str
    title: str
    difficulty: str
    description: str
    base_rates: Rates
    segments: Tuple[Segment, ...] = ()
    emergency_prob: float = 0.0
    max_steps: int = 60
    queue_cap: int = 25
    initial_queue_max: int = 5

    def rates(self, step: int) -> Rates:
        """Mean arrivals per lane for the given (1-based) step."""
        for first, last, rates in self.segments:
            if first <= step <= last:
                return rates
        return self.base_rates

    def to_dict(self) -> Dict:
        return {
            "name": self.name,
            "title": self.title,
            "difficulty": self.difficulty,
            "description": self.description,
            "max_steps": self.max_steps,
            "queue_cap": self.queue_cap,
            "emergency_prob": self.emergency_prob,
        }


SCENARIOS: Dict[str, Scenario] = {
    s.name: s
    for s in [
        Scenario(
            name="steady_flow",
            title="Steady flow",
            difficulty="easy",
            description="Moderate, constant traffic with slightly more north-south demand. No emergencies.",
            base_rates=(0.6, 0.6, 0.5, 0.5),
        ),
        Scenario(
            name="emergency_response",
            title="Emergency response",
            difficulty="medium",
            description="Busier steady traffic, plus emergency vehicles that need a green light quickly.",
            base_rates=(0.7, 0.7, 0.6, 0.6),
            emergency_prob=0.07,
        ),
        Scenario(
            name="rush_hour",
            title="Rush hour",
            difficulty="hard",
            description=(
                "Demand shifts mid-episode: a north-south rush (steps 15-35), then an east-west "
                "rush (steps 36-50), with emergencies throughout. Traffic runs near capacity, so "
                "neglecting one direction quickly fills it to the queue cap."
            ),
            base_rates=(0.6, 0.6, 0.5, 0.5),
            segments=(
                (15, 35, (1.2, 1.2, 0.4, 0.4)),
                (36, 50, (0.4, 0.4, 1.1, 1.1)),
            ),
            emergency_prob=0.05,
        ),
    ]
}

TASK_NAMES: List[str] = list(SCENARIOS)
DEFAULT_TASK = "steady_flow"


def get_scenario(name: str) -> Scenario:
    try:
        return SCENARIOS[name]
    except KeyError:
        raise ValueError(f"Unknown task {name!r}; expected one of {TASK_NAMES}") from None
