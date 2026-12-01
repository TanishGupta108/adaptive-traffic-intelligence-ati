import pytest
from fastapi.testclient import TestClient

from app import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_openenv_endpoints(client):
    assert client.get("/health").json()["status"] == "healthy"
    assert client.get("/metadata").json()["name"] == "adaptive-traffic-intelligence"
    schema = client.get("/schema").json()
    assert "phase" in schema["action"]["properties"]
    assert "queues" in schema["observation"]["properties"]


def test_http_reset_and_step_shapes(client):
    r = client.post("/reset", json={"seed": 1, "task": "rush_hour"})
    assert r.status_code == 200
    body = r.json()
    assert body["done"] is False and body["reward"] is None
    assert body["observation"]["task"] == "rush_hour"
    assert len(body["observation"]["queues"]) == 4

    r = client.post("/step", json={"action": {"phase": 1}})
    assert r.status_code == 200
    assert set(r.json()) == {"observation", "reward", "done"}


@pytest.mark.parametrize("action", [{"phase": 2}, {"phase": -1}, {}, {"phase": 0, "extra": 1}])
def test_invalid_actions_rejected(client, action):
    assert client.post("/step", json={"action": action}).status_code == 422


def test_websocket_full_episode(client):
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "reset", "data": {"seed": 4, "task": "emergency_response"}})
        msg = ws.receive_json()
        assert msg["type"] == "observation"
        assert msg["data"]["observation"]["task"] == "emergency_response"
        steps = 0
        while True:
            ws.send_json({"type": "step", "data": {"phase": steps // 5 % 2}})
            msg = ws.receive_json()
            steps += 1
            if msg["data"]["done"]:
                break
        assert steps == 60
        ws.send_json({"type": "step", "data": {"phase": 0}})
        assert ws.receive_json()["type"] == "error"
        ws.send_json({"type": "state"})
        state = ws.receive_json()["data"]
        assert state["step_count"] == 60 and state["task"] == "emergency_response"


def test_websocket_sessions_are_isolated(client):
    with client.websocket_connect("/ws") as a, client.websocket_connect("/ws") as b:
        a.send_json({"type": "reset", "data": {"seed": 1, "task": "steady_flow"}})
        a.receive_json()
        b.send_json({"type": "reset", "data": {"seed": 1, "task": "rush_hour"}})
        b.receive_json()
        for _ in range(3):
            a.send_json({"type": "step", "data": {"phase": 0}})
            a.receive_json()
        a.send_json({"type": "state"})
        b.send_json({"type": "state"})
        sa, sb = a.receive_json()["data"], b.receive_json()["data"]
        assert (sa["task"], sa["step_count"]) == ("steady_flow", 3)
        assert (sb["task"], sb["step_count"]) == ("rush_hour", 0)


def test_front_page_assets_exist(client):
    import re

    html = client.get("/").text
    for src in re.findall(r'src="(/static/[^"]+)"', html):
        assert client.get(src).status_code == 200, src


def test_dashboard_and_api(client):
    front = client.get("/")
    assert front.status_code == 200 and "Run the lights." in front.text
    dashboard = client.get("/play")
    assert dashboard.status_code == 200 and 'id="junction"' in dashboard.text
    for asset in (
        "styles.css",
        "app.js",
        "tokens.css",
        "base.css",
        "site/site.css",
        "site/site.js",
        "site/tokens.css",
        "site/base.css",
    ):
        assert client.get(f"/static/{asset}").status_code == 200

    info = client.get("/api/tasks").json()
    assert [t["name"] for t in info["tasks"]] == ["steady_flow", "emergency_response", "rush_hour", "incident"]
    assert {p["name"] for p in info["policies"]} == {"random", "fixed_timer", "adaptive", "trained"}

    obs = {
        "queues": [0, 0, 9, 9],
        "signal": 0,
        "phase_time": 3,
        "red_time": [0, 0, 4, 4],
        "emergency_lane": -1,
        "step": 5,
        "task": "steady_flow",
        "emergency_wait": 0,
        "max_steps": 60,
        "queue_cap": 25,
        "capacity": [2, 2, 2, 2],
    }
    assert client.post("/api/policy", json={"policy": "adaptive", "observation": obs}).json() == {"phase": 1}
    assert client.post("/api/policy", json={"policy": "trained", "observation": obs}).json()["phase"] in (0, 1)
    assert client.post("/api/policy", json={"policy": "nope", "observation": obs}).status_code == 404

    score = client.post("/api/grade", json={"task": "rush_hour", "total_reward": -800, "steps": 60}).json()["score"]
    assert 0 < score < 1
    assert client.post("/api/grade", json={"task": "nope", "total_reward": 0, "steps": 1}).status_code == 404
