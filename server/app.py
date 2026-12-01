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
import os
from pathlib import Path
from typing import List, Optional

from fastapi import HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from openenv.core.env_server.http_server import create_app
from pydantic import BaseModel, Field

from ati.environment import TrafficEnvironment
from ati.grading import ANCHORS, grade
from ati.models import TrafficAction, TrafficObservation
from ati.policies import POLICY_DESCRIPTIONS, get_policy
from ati.scenarios import SCENARIOS

STATIC_DIR = Path(__file__).parent / "static"
MAX_SESSIONS = int(os.environ.get("ATI_MAX_SESSIONS", "64"))

app = create_app(
    TrafficEnvironment,
    TrafficAction,
    TrafficObservation,
    env_name="adaptive-traffic-intelligence",
    max_concurrent_envs=MAX_SESSIONS,
)
app.title = "Adaptive Traffic Intelligence"


class PolicyObservation(BaseModel):
    queues: List[int] = Field(..., min_length=4, max_length=4)
    signal: int = Field(..., ge=0, le=1)
    phase_time: int = Field(..., ge=0)
    red_time: List[int] = Field(..., min_length=4, max_length=4)
    emergency_lane: int = Field(..., ge=-1, le=3)
    step: int = Field(..., ge=0)


class PolicyRequest(BaseModel):
    policy: str
    observation: PolicyObservation
    seed: Optional[int] = None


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
    }


@app.post("/api/policy")
def api_policy(request: PolicyRequest):
    try:
        policy = get_policy(request.policy, request.seed)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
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
