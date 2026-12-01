import statistics

import pytest

from ati.grading import ANCHORS, EPS, grade, measure, score_per_step
from ati.policies import adaptive, fixed_timer, make_random
from ati.scenarios import TASK_NAMES
from tasks import emergency_response, graders, incident, rush_hour, steady_flow

HELD_OUT = range(500, 540)


@pytest.mark.parametrize("task", TASK_NAMES)
def test_anchor_scores(task):
    a = ANCHORS[task]
    assert score_per_step(task, a["random"]) == pytest.approx(0.1)
    assert score_per_step(task, a["adaptive"]) == pytest.approx(0.9)


@pytest.mark.parametrize("task", TASK_NAMES)
def test_scores_strictly_inside_unit_interval(task):
    for total in (-1e12, -1e5, -1000, 0, 1e5, 1e12):
        s = grade(task, total)
        assert EPS <= s <= 1 - EPS
        assert 0 < round(s, 6) < 1


@pytest.mark.parametrize("task", TASK_NAMES)
def test_policy_ranking_on_held_out_seeds(task):
    rand = measure(task, make_random, HELD_OUT)
    fixed = measure(task, lambda s: fixed_timer, HELD_OUT)
    ref = measure(task, lambda s: adaptive, HELD_OUT)
    assert rand < fixed < ref


@pytest.mark.parametrize("task", TASK_NAMES)
def test_calibration_holds_on_held_out_seeds(task):
    assert score_per_step(task, measure(task, make_random, HELD_OUT)) < 0.25
    assert score_per_step(task, measure(task, lambda s: adaptive, HELD_OUT)) > 0.8


def test_graders_and_task_modules_agree():
    for module, grader in [
        (steady_flow, graders.grade_steady_flow),
        (emergency_response, graders.grade_emergency_response),
        (rush_hour, graders.grade_rush_hour),
        (incident, graders.grade_incident),
    ]:
        total = module.run_task(seed=3)
        assert grader(total) == graders.grade(total, task=module.TASK)
        assert grader(total) > grader(module.run_task(policy=make_random(3), seed=3))


def test_run_task_is_reproducible():
    assert rush_hour.run_task(seed=9) == rush_hour.run_task(seed=9)
    scores = [graders.grade_rush_hour(rush_hour.run_task(seed=s)) for s in range(10)]
    assert statistics.mean(scores) > 0.8


def test_trained_policy_beats_the_reference_on_held_out_seeds():
    from ati.trained import trained

    for task in ("rush_hour", "incident"):
        assert measure(task, lambda s: trained, HELD_OUT) > measure(task, lambda s: adaptive, HELD_OUT)
