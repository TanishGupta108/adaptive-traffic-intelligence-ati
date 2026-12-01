"""Golden episodes: exact totals for one seed per task.

The grader's calibration anchors assume that a seed always produces the same
traffic. If these fail after a Python upgrade or a simulator change that was
meant to be neutral, the random stream has changed: recalibrate
(python -m ati.grading) and update the README's tables, or find the regression.
"""

import pytest

from ati.policies import fixed_timer
from tasks.common import run_task

GOLDEN = {
    # task: (adaptive total, fixed_timer total), seed 123
    "steady_flow": (-411.0, -571.0),
    "emergency_response": (-652.0, -1100.0),
    "rush_hour": (-870.0, -1529.0),
    "incident": (-1468.0, -2142.0),
}


@pytest.mark.parametrize("task", sorted(GOLDEN))
def test_golden_episode(task):
    adaptive_total, fixed_total = GOLDEN[task]
    assert run_task(task, seed=123) == adaptive_total
    assert run_task(task, fixed_timer, seed=123) == fixed_total
