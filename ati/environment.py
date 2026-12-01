"""OpenEnv Environment wrapping the simulator."""
import uuid
from typing import Any, Optional

from openenv.core.env_server.interfaces import Environment
from openenv.core.env_server.types import EnvironmentMetadata

from ati.models import TrafficAction, TrafficObservation, TrafficState
from ati.scenarios import DEFAULT_TASK
from ati.sim import TrafficSim


class TrafficEnvironment(Environment[TrafficAction, TrafficObservation, TrafficState]):
    """Each instance holds one independent episode, so sessions never share state."""

    SUPPORTS_CONCURRENT_SESSIONS = True

    def __init__(self):
        super().__init__()
        self._sim = TrafficSim(DEFAULT_TASK)
        self._episode_id: Optional[str] = None

    def reset(
        self,
        seed: Optional[int] = None,
        episode_id: Optional[str] = None,
        task: Optional[str] = None,
        **kwargs: Any,
    ) -> TrafficObservation:
        """Start an episode. `task` picks the scenario (default: steady_flow)."""
        self._episode_id = episode_id or str(uuid.uuid4())
        obs = self._sim.reset(task=task or DEFAULT_TASK, seed=seed)
        return TrafficObservation(**obs, reward=None, done=False)

    def step(self, action: TrafficAction, timeout_s: Optional[float] = None, **kwargs: Any) -> TrafficObservation:
        obs = self._sim.step(action.phase)
        return TrafficObservation(**obs, reward=self._sim.last_reward, done=self._sim.done)

    @property
    def state(self) -> TrafficState:
        return TrafficState(episode_id=self._episode_id, **self._sim.stats())

    def get_metadata(self) -> EnvironmentMetadata:
        return EnvironmentMetadata(
            name="adaptive-traffic-intelligence",
            description="Traffic signal control at a 4-lane intersection with emergency vehicle priority.",
            version="2.0.0",
            author="Tanish Gupta",
        )
