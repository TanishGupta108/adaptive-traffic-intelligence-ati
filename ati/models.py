"""OpenEnv data models: the typed action, observation and state sent over the wire."""

from openenv.core.env_server.types import Action, Observation, State
from pydantic import Field


class TrafficAction(Action):
    phase: int = Field(..., ge=0, le=1, description="Phase to make green: 0 = north-south, 1 = east-west")


class TrafficObservation(Observation):
    task: str = Field(..., description="Scenario being played")
    queues: list[int] = Field(..., description="Cars queued per lane [N, S, E, W]")
    signal: int = Field(..., description="Green phase: 0 = north-south, 1 = east-west")
    phase_time: int = Field(..., description="Steps since the current phase turned green (0 = all-red transition)")
    red_time: list[int] = Field(..., description="Steps each non-empty lane has waited without moving [N, S, E, W]")
    emergency_lane: int = Field(..., description="Lane (0-3) with a waiting emergency vehicle, or -1 if none")
    emergency_wait: int = Field(..., description="Steps the current emergency vehicle has waited")
    step: int = Field(..., description="Steps taken so far in this episode")
    max_steps: int = Field(..., description="Episode length")
    queue_cap: int = Field(..., description="Maximum cars per lane; extra arrivals are turned away")
    capacity: list[int] = Field(..., description="Cars each lane can discharge on its next green step [N, S, E, W]")
    passed: int = Field(0, description="Cars that went through on the last step")
    arrived: int = Field(0, description="Cars that joined a queue on the last step")
    overflow: int = Field(0, description="Cars turned away on the last step")
    switched: bool = Field(False, description="Whether the last step was an all-red transition")
    emergency_cleared: bool = Field(False, description="Whether an emergency vehicle passed on the last step")


class TrafficState(State):
    task: str = ""
    seed: int | None = None
    done: bool = False
    total_reward: float = 0.0
    total_passed: int = 0
    total_overflow: int = 0
    emergencies_seen: int = 0
    emergencies_cleared: int = 0
    emergency_wait_total: int = 0
    max_red_time: int = 0
