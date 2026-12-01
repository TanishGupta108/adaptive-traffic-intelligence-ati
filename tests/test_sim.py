import pytest

from ati.scenarios import SCENARIOS, TASK_NAMES, get_scenario
from ati.sim import EMERGENCY_PENALTY, EpisodeFinishedError, TrafficSim


def play(sim, phases):
    for p in phases:
        sim.step(p)
    return sim


@pytest.mark.parametrize("task", TASK_NAMES)
def test_same_seed_same_episode(task):
    a = play(TrafficSim(task, 7), [0, 1, 1, 0] * 15)
    b = play(TrafficSim(task, 7), [0, 1, 1, 0] * 15)
    assert a.stats() == b.stats()
    assert a.observation() == b.observation()


def test_different_seeds_differ():
    assert (
        TrafficSim("rush_hour", 1).observation()["queues"] != TrafficSim("rush_hour", 2).observation()["queues"]
        or play(TrafficSim("rush_hour", 1), [0] * 10).stats() != play(TrafficSim("rush_hour", 2), [0] * 10).stats()
    )


def test_episode_length_and_done():
    sim = TrafficSim("steady_flow", 0)
    for _ in range(sim.scenario.max_steps - 1):
        sim.step(0)
        assert not sim.done
    sim.step(0)
    assert sim.done
    with pytest.raises(EpisodeFinishedError):
        sim.step(0)


@pytest.mark.parametrize("bad", [-1, 2, 5])
def test_invalid_phase_rejected(bad):
    with pytest.raises(ValueError):
        TrafficSim("steady_flow", 0).step(bad)


def test_switching_is_an_all_red_step():
    sim = TrafficSim("steady_flow", 0)
    sim.queues = [5, 5, 5, 5]
    obs = sim.step(1)
    assert obs["switched"] and obs["phase_time"] == 0 and obs["passed"] == 0
    obs = sim.step(1)
    assert not obs["switched"] and obs["phase_time"] == 1 and obs["passed"] == 4


def test_green_lanes_discharge_two_cars_each():
    sim = TrafficSim("steady_flow", 0)
    sim.queues = [5, 1, 9, 9]
    obs = sim.step(0)
    assert obs["passed"] == 3  # 2 from north, 1 from south


def test_queue_cap_and_overflow():
    sim = TrafficSim("rush_hour", 0)
    cap = sim.scenario.queue_cap
    sim.queues = [cap, cap, cap, cap]
    total_overflow = 0
    for _ in range(5):
        obs = sim.step(1)
        assert max(obs["queues"]) <= cap
        total_overflow += obs["overflow"]
    assert total_overflow > 0
    assert sim.total_overflow == total_overflow


def test_emergency_waits_on_red_and_clears_on_green():
    sim = TrafficSim("emergency_response", 0)
    sim.emergency_lane = 2  # east, needs phase 1
    sim.emergency_wait = 0
    obs = sim.step(0)  # wrong phase: waits
    assert obs["emergency_lane"] == 2 and obs["emergency_wait"] == 1
    assert sim.last_reward <= -(sum(obs["queues"])) - EMERGENCY_PENALTY + 1e-9
    sim.step(1)  # all-red transition: still waiting
    assert sim.emergency_lane == 2
    sim.step(1)  # green for east: clears
    assert sim.last_emergency_cleared and sim.emergencies_cleared == 1


def test_no_emergencies_in_steady_flow():
    sim = play(TrafficSim("steady_flow", 3), [0, 0, 1, 1] * 15)
    assert sim.emergencies_seen == 0


def test_rush_hour_rates_shift():
    sc = get_scenario("rush_hour")
    assert sc.rates(20)[0] > sc.rates(20)[2]
    assert sc.rates(40)[2] > sc.rates(40)[0]
    assert sc.rates(5) == sc.base_rates


def test_reward_is_never_positive():
    for task in SCENARIOS:
        sim = TrafficSim(task, 11)
        while not sim.done:
            sim.step(sim.step_count // 4 % 2)
            assert sim.last_reward <= 0


def test_unknown_task():
    with pytest.raises(ValueError):
        TrafficSim("nope")


def test_incident_cuts_capacity():
    sim = TrafficSim("incident", 0)
    assert sim.observation()["capacity"] == [2, 2, 2, 2]
    while sim.step_count < 14:
        sim.step(0)
    assert sim.observation()["capacity"] == [1, 1, 2, 2]  # capacity for the next step (15)
    sim.queues = [9, 9, 0, 0]
    obs = sim.step(0)
    assert obs["passed"] == 2  # one car per north-south lane during the incident
