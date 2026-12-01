import re
from types import SimpleNamespace

import inference
from ati.policies import adaptive
from ati.sim import TrafficSim

LINE = re.compile(r"^\[(START|STEP|END)\] ")


def test_output_format_without_llm(capsys, monkeypatch):
    monkeypatch.delenv("API_BASE_URL", raising=False)
    inference.main(["--seed", "0"])
    out = capsys.readouterr().out.splitlines()
    assert all(LINE.match(line) for line in out)
    ends = [line for line in out if line.startswith("[END]")]
    assert len(ends) == 3
    for line in ends:
        score = float(re.search(r"score=([0-9.]+)", line).group(1))
        assert 0 < score < 1
        assert "steps=60" in line
    for line in out:
        if line.startswith("[STEP]"):
            assert 0 < float(line.split("reward=")[1]) < 1


def fake_client(reply=None, error=None):
    def create(**kwargs):
        if error:
            raise error
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=reply))])

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


def test_llm_reply_is_used():
    policy = inference.LLMPolicy(fake_client(reply=" 1."), "m", 1)
    obs = TrafficSim("steady_flow", 0).observation()
    assert policy(obs) == 1 and policy.fallbacks == 0


def test_llm_failures_fall_back_to_adaptive():
    obs = TrafficSim("rush_hour", 0).observation()
    for client in (fake_client(error=TimeoutError("slow")), fake_client(reply="maybe"), fake_client(reply=None)):
        policy = inference.LLMPolicy(client, "m", 1)
        assert policy(obs) == adaptive(obs)
        assert policy.fallbacks == 1


def test_prompt_describes_state():
    sim = TrafficSim("rush_hour", 0)
    sim.emergency_lane = 3
    text = inference.LLMPolicy.describe(sim.observation())
    assert "west approach" in text and "Step 0 of 60" in text
