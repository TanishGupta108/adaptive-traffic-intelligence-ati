"""Hard task: rush_hour. See ati/scenarios.py for the traffic pattern."""

from tasks.common import run_task as _run_task

TASK = "rush_hour"


def run_task(policy=None, seed=None):
    return _run_task(TASK, policy, seed)
