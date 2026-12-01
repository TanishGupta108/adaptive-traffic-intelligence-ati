"""Python client for a running ATI server (OpenEnv EnvClient over WebSocket).

    from client import ATIEnv
    from ati.models import TrafficAction

    with ATIEnv(base_url="http://localhost:7860").sync() as env:
        result = env.reset(task="rush_hour", seed=0)
        while not result.done:
            result = env.step(TrafficAction(phase=0))
        print(env.state().total_reward)

Each client gets its own environment on the server.
"""
from typing import Dict

from openenv.core import EnvClient
from openenv.core.client_types import StepResult

from ati.models import TrafficAction, TrafficObservation, TrafficState


class ATIEnv(EnvClient[TrafficAction, TrafficObservation, TrafficState]):
    def _step_payload(self, action: TrafficAction) -> Dict:
        return {"phase": action.phase}

    def _parse_result(self, payload: Dict) -> StepResult[TrafficObservation]:
        observation = TrafficObservation(
            **payload.get("observation", {}),
            reward=payload.get("reward"),
            done=payload.get("done", False),
        )
        return StepResult(observation=observation, reward=payload.get("reward"), done=payload.get("done", False))

    def _parse_state(self, payload: Dict) -> TrafficState:
        return TrafficState(**payload)
