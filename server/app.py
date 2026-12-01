"""HTTP + WebSocket server.

OpenEnv routes (from openenv's create_app):
    POST /reset, POST /step, GET /state     stateless: each request uses a fresh environment
    WS   /ws                                one persistent environment per connection
    GET  /health, /metadata, /schema; POST /mcp
Extra routes for the dashboard:
    GET  /                 the front page (server/static/site)
    GET  /play             the dashboard (server/static)
    GET  /api/tasks        scenarios, policies and grading anchors
    POST /api/policy       ask a built-in policy for an action
    POST /api/grade        score an episode
"""

import mimetypes
import os
from pathlib import Path

from fastapi import HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from openenv.core.env_server.http_server import create_app
from openenv.core.env_server.types import ConcurrencyConfig
from pydantic import BaseModel, Field

from ati.environment import TrafficEnvironment
from ati.grading import ANCHORS, HIGH_SCORE, LOW_SCORE, grade
from ati.models import TrafficAction, TrafficObservation
from ati.policies import POLICY_DESCRIPTIONS, get_policy
from ati.scenarios import SCENARIOS
from server.limits import RateLimitMiddleware

STATIC_DIR = Path(__file__).parent / "static"

# Limits for a public deployment; each can be changed with an environment variable
MAX_SESSIONS = int(os.environ.get("ATI_MAX_SESSIONS", "64"))
SESSION_TIMEOUT = float(os.environ.get("ATI_SESSION_TIMEOUT", "300"))  # idle seconds before a session is closed
RATE_PER_SECOND = float(os.environ.get("ATI_RATE_PER_SECOND", "20"))
RATE_BURST = int(os.environ.get("ATI_RATE_BURST", "100"))
WS_PER_IP = int(os.environ.get("ATI_WS_PER_IP", "4"))

mimetypes.add_type("font/woff2", ".woff2")

app = create_app(
    TrafficEnvironment,
    TrafficAction,
    TrafficObservation,
    env_name="adaptive-traffic-intelligence",
    concurrency_config=ConcurrencyConfig(max_concurrent_envs=MAX_SESSIONS, session_timeout=SESSION_TIMEOUT),
)
app.title = "Adaptive Traffic Intelligence"
app.add_middleware(RateLimitMiddleware, rate_per_second=RATE_PER_SECOND, burst=RATE_BURST, ws_per_ip=WS_PER_IP)


class PolicyObservation(BaseModel):
    task: str
    queues: list[int] = Field(..., min_length=4, max_length=4)
    signal: int = Field(..., ge=0, le=1)
    phase_time: int = Field(..., ge=0)
    red_time: list[int] = Field(..., min_length=4, max_length=4)
    emergency_lane: int = Field(..., ge=-1, le=3)
    emergency_wait: int = Field(..., ge=0)
    step: int = Field(..., ge=0)
    max_steps: int = Field(..., ge=1)
    queue_cap: int = Field(..., ge=1)
    capacity: list[int] = Field(..., min_length=4, max_length=4)


class PolicyRequest(BaseModel):
    policy: str
    observation: PolicyObservation
    seed: int | None = None


class GradeRequest(BaseModel):
    task: str
    total_reward: float
    steps: int = Field(..., ge=1)


@app.get("/api/tasks")
def api_tasks():
    return {
        "tasks": [s.to_dict() for s in SCENARIOS.values()],
        "policies": [{"name": n, "description": d} for n, d in POLICY_DESCRIPTIONS.items()],
        "anchors": ANCHORS,
        "score_curve": {"low": LOW_SCORE, "high": HIGH_SCORE},
    }


@app.post("/api/policy")
def api_policy(request: PolicyRequest):
    try:
        policy = get_policy(request.policy, request.seed)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"phase": policy(request.observation.model_dump())}


@app.post("/api/grade")
def api_grade(request: GradeRequest):
    if request.task not in SCENARIOS:
        raise HTTPException(status_code=404, detail=f"Unknown task {request.task!r}")
    return {"score": grade(request.task, request.total_reward, request.steps)}


@app.get("/", include_in_schema=False)
def front_page():
    return FileResponse(STATIC_DIR / "site" / "index.html")


@app.get("/play", include_in_schema=False)
def dashboard():
    return FileResponse(STATIC_DIR / "index.html")


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


def main():
    import uvicorn

    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "7860"))
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    main()
