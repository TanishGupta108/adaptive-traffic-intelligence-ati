"""Graders referenced by openenv.yaml. Each maps an episode's total reward to (0, 1).

Calibration: the random policy scores about 0.1, the adaptive reference about 0.9.
See ati/grading.py.
"""

from ati.grading import grade as _grade


def grade(score: float, task: str = "steady_flow", steps: int = 0) -> float:
    return _grade(task, score, steps)


def grade_steady_flow(score: float) -> float:
    return _grade("steady_flow", score)


def grade_emergency_response(score: float) -> float:
    return _grade("emergency_response", score)


def grade_rush_hour(score: float) -> float:
    return _grade("rush_hour", score)


def grade_incident(score: float) -> float:
    return _grade("incident", score)
