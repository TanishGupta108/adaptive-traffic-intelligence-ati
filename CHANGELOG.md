# Changelog

## 2.1.0

### Added
- A fourth task, `incident` (expert): a crash halves north–south capacity while north–south demand peaks.
- A trained PPO agent (`trained` policy) that beats the hand-tuned reference on every task, run in pure Python. `scripts/train_ppo.py` reproduces it.
- A Gymnasium wrapper (`ati.gym_env.TrafficGymEnv`) for training your own agents, and a `train` extra.
- A `capacity` field in the observation.
- Per-client rate limits and WebSocket limits, and a 5-minute idle timeout for sessions, all configurable (see the README's Limits section).
- A recording of an episode on the website, which pauses off-screen and under reduced motion.
- Browser tests (Playwright), golden-episode reproducibility tests, `ruff` and `mypy`.
- An MIT license.

### Changed
- `/api/policy` now needs the full observation (the trained agent reads the task, capacity and emergency wait).
- The dashboard computes the live score in the browser from `/api/tasks`; the final score still comes from `/api/grade`.
- The font is served from `/static/fonts` instead of Google Fonts.

## 2.0.0

A rebuild on OpenEnv's server framework.

### Changed (breaking)
- Actions are `{"phase": 0}` or `{"phase": 1}` (which direction gets green) instead of a bare `0`/`1` meaning keep/switch.
- Observations are typed objects with named fields instead of a 7-number list.
- HTTP `/reset` and `/step` are stateless, following OpenEnv's standard; episodes run over the `/ws` WebSocket, one environment per connection.
- Tasks are scenarios (`steady_flow`, `emergency_response`, `rush_hour`) that score any agent, replacing fixed-policy tasks.
- Scores are calibrated so a random policy scores about 0.1 and the reference about 0.9.

### Added
- The dashboard (`/play`) and website (`/`), the OpenEnv client, `benchmark.py`, and tests.

### Removed
- Docker. The server runs as a plain Python process.
