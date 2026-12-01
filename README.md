---
title: Adaptive Traffic Intelligence
emoji: 🚦
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: "6.32.0"
python_version: "3.11"
app_file: app.py
pinned: false
---

# Adaptive Traffic Intelligence (ATI)

An [OpenEnv](https://github.com/meta-pytorch/OpenEnv) environment for traffic-signal control. An agent runs the lights at a four-way intersection: it keeps traffic moving, lets emergency vehicles through, and avoids starving any approach. The project includes three graded tasks, built-in baseline policies, an optional LLM agent, and a live dashboard.

![The ATI dashboard during a rush-hour episode](docs/dashboard.png)

---

## Contents

- [How the environment works](#how-the-environment-works)
- [Tasks and grading](#tasks-and-grading)
- [Baselines](#baselines)
- [Quick start](#quick-start)
- [Connecting an agent](#connecting-an-agent)
- [The dashboard](#the-dashboard)
- [API reference](#api-reference)
- [Development](#development)
- [Deployment](#deployment)
- [Project structure](#project-structure)

---

## How the environment works

One intersection with four approaches (north, south, east, west) and two signal phases: **phase 0** gives north–south a green light, **phase 1** gives east–west a green light.

Each step the agent chooses which phase should be green:

1. **Same phase as now:** each green lane lets up to **2 cars** through.
2. **Other phase:** the step is an **all-red transition**, and nothing moves. Flipping back and forth wastes time.
3. New cars arrive at random, at each scenario's rates. A lane holds at most **25 cars**; extra arrivals are turned away.
4. An emergency vehicle may appear in a random lane. It passes on the first green, non-transition step for its lane.

An episode lasts **60 steps**.

### Action

```json
{"phase": 0}
```

`phase` must be `0` or `1`; anything else is rejected (HTTP `422`).

### Observation

| Field | Meaning |
|---|---|
| `task` | Scenario being played |
| `queues` | Cars queued per lane `[N, S, E, W]` |
| `signal` | Green phase: `0` north–south, `1` east–west |
| `phase_time` | Steps since this phase turned green (`0` during the all-red step) |
| `red_time` | Steps each non-empty lane has waited without moving `[N, S, E, W]` |
| `emergency_lane` | Lane `0`–`3` with a waiting emergency vehicle, or `-1` |
| `emergency_wait` | Steps the current emergency vehicle has waited |
| `step`, `max_steps` | Progress through the episode, so the agent can anticipate rush hour |
| `queue_cap` | Maximum cars per lane |
| `passed`, `arrived`, `overflow` | Cars through, arriving and turned away on the last step |
| `switched`, `emergency_cleared` | What happened on the last step |

### Reward

Every step's reward is zero or negative; closer to zero is better.

```text
reward = -(cars queued)
         - 20  if an emergency vehicle had to wait this step
         - 5   per car turned away
```

The total reward of an episode is the negative of the vehicle-steps spent waiting, plus the emergency and overflow penalties.

---

## Tasks and grading

| Task | Difficulty | Traffic |
|---|---|---|
| `steady_flow` | Easy | Moderate, constant traffic, slightly heavier north–south. No emergencies. |
| `emergency_response` | Medium | Busier constant traffic, plus emergency vehicles (7% chance per step when none is waiting). |
| `rush_hour` | Hard | Demand shifts: a north–south rush in steps 15–35, then an east–west rush in steps 36–50, with emergencies throughout. Runs near capacity. |

Each task's `run_task(policy=None, seed=None)` in [tasks/](tasks/) plays one episode and returns its total reward. A policy is any function from an observation dict to a phase; the default is the adaptive reference policy. Graders in [tasks/graders.py](tasks/graders.py) map the total reward to a score strictly between 0 and 1.

**How scores are calibrated.** For each task, two anchors are measured over 200 seeded episodes: the random policy's mean reward per step (score **0.1**) and the adaptive reference policy's (score **0.9**). A logistic curve runs through both anchors, so beating the reference still scores higher, up to 0.999999. The anchors live in [ati/grading.py](ati/grading.py), and `python -m ati.grading` recomputes them, exiting non-zero if they are stale. CI runs this check.

---

## Baselines

100 episodes per task (seeds 1000–1099, separate from the calibration seeds). Reproduce with `python benchmark.py`.

| Task | Policy | Mean score | Reward/step | Cars through | Wait per emergency | Longest red |
|---|---|--:|--:|--:|--:|--:|
| steady_flow | random | 0.170 | -27.7 | 102 | n/a | 16.5 steps |
| steady_flow | fixed_timer | 0.808 | -11.0 | 134 | n/a | 9.0 steps |
| steady_flow | adaptive | 0.896 | -8.0 | 135 | n/a | 8.8 steps |
| emergency_response | random | 0.163 | -40.4 | 110 | 3.8 steps | 16.5 steps |
| emergency_response | fixed_timer | 0.800 | -17.0 | 153 | 2.6 steps | 9.0 steps |
| emergency_response | adaptive | 0.888 | -12.5 | 154 | 0.5 steps | 9.0 steps |
| rush_hour | random | 0.132 | -44.0 | 107 | 3.7 steps | 16.5 steps |
| rush_hour | fixed_timer | 0.740 | -20.7 | 159 | 2.4 steps | 9.0 steps |
| rush_hour | adaptive | 0.893 | -13.5 | 163 | 0.4 steps | 10.8 steps |

The policies are defined in [ati/policies.py](ati/policies.py):
- **random** picks a phase at random.
- **fixed_timer** is a conventional light that gives each phase 8 steps.
- **adaptive** is the reference. It serves emergencies first; otherwise it switches when the other direction has 6 or more extra cars or a lane has waited 10 steps, and it holds each green for at least 2 steps. These thresholds were tuned by grid search.

Random's mean score sits a little above 0.1 because a mean of per-episode scores isn't the score of the mean reward.

**LLM agent:** `python benchmark.py --llm` adds a row for the configured model. These numbers haven't been measured yet, because they depend on the model you point it at.

---

## Quick start

Requires Python 3.11+.

```bash
git clone https://github.com/TanishGupta108/adaptive-traffic-intelligence-ati.git
cd adaptive-traffic-intelligence-ati
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Or with [uv](https://docs.astral.sh/uv/), which uses the exact versions in `uv.lock`: `uv sync`.

| Command | What it does |
|---|---|
| `python app.py` | Starts the server on http://localhost:7860: the front page at `/`, the dashboard at `/play` (`PORT` and `HOST` override). `uv run server` does the same. |
| `python inference.py` | Plays every task once and prints `[START]`/`[STEP]`/`[END]` lines with scores. Add `--task rush_hour --seed 0` to narrow it. |
| `python benchmark.py` | Regenerates the baseline table. |

### Using an LLM as the agent

`inference.py` asks an LLM for each action when `API_BASE_URL` is set:

| Variable | Purpose |
|---|---|
| `API_BASE_URL` | OpenAI-compatible endpoint; enables the LLM |
| `API_KEY` | Key for that endpoint (falls back to `HF_TOKEN`) |
| `MODEL_NAME` | Model name (default `gpt-4o-mini`) |
| `LLM_TIMEOUT` | Seconds per call (default 10). Calls are never retried. |

The prompt explains the rules and costs and describes the full state, including the step number and how long each lane has waited. If a call fails, times out, or returns no `0` or `1`, that step uses the adaptive policy, and the number of fallbacks is reported at the end.

---

## Connecting an agent

**In-process** (fastest, for training):

```python
from ati.sim import TrafficSim

sim = TrafficSim("rush_hour", seed=0)
obs = sim.observation()
while not sim.done:
    obs = sim.step(my_policy(obs))
print(sim.total_reward)
```

**Over the network** with the OpenEnv client. Each connection gets its own environment on the server:

```python
from client import ATIEnv
from ati.models import TrafficAction

with ATIEnv(base_url="http://localhost:7860").sync() as env:
    result = env.reset(task="rush_hour", seed=0)
    while not result.done:
        result = env.step(TrafficAction(phase=0))
    print(env.state().total_reward)
```

---

## The dashboard

The server's root URL (`/`) is a front page that tours the project with screenshots and the measured scores. The dashboard itself is at `/play`, where you can:
- pick a scenario and seed;
- drive the lights yourself (buttons, or <kbd>N</kbd> / <kbd>E</kbd>);
- let a built-in policy play (<kbd>Space</kbd> to play or pause), at three speeds.

You see the intersection with each queue, the lane board, live reward and score, a per-step chart (with a table view), and the final score against the random and adaptive anchors. The scenario, seed, mode and policy are kept in the URL, so a run can be shared.

The dashboard uses the same WebSocket protocol as any agent, so it gets its own environment and never interferes with another session.

---

## API reference

OpenEnv's standard routes:

| Method | Path | Notes |
|---|---|---|
| `WS` | `/ws` | **Use this for episodes.** One environment per connection. Messages: `{"type": "reset", "data": {"task": "rush_hour", "seed": 0}}`, `{"type": "step", "data": {"phase": 1}}`, `{"type": "state"}`. |
| `POST` | `/reset` | Body `{"task": ..., "seed": ...}`. Stateless: each HTTP call uses a fresh environment. |
| `POST` | `/step` | Body `{"action": {"phase": 0}}`. Stateless, so it is only useful for checking the API. |
| `GET` | `/state`, `/health`, `/metadata`, `/schema` | Standard OpenEnv endpoints. |
| `POST` | `/mcp` | OpenEnv's JSON-RPC endpoint. |

Routes for the dashboard:

| Method | Path | Notes |
|---|---|---|
| `GET` | `/` | The front page |
| `GET` | `/play` | The dashboard |
| `GET` | `/api/tasks` | Scenarios, policies and grading anchors |
| `POST` | `/api/policy` | `{"policy": "adaptive", "observation": {...}}` returns `{"phase": 1}` |
| `POST` | `/api/grade` | `{"task": "rush_hour", "total_reward": -800, "steps": 60}` returns `{"score": 0.90}` |

Interactive API docs are at `/docs`.

---

## Development

```bash
pip install -e ".[dev]"
python -m pytest            # simulator, grading, server, WebSocket sessions, inference
python -m ati.grading       # check the grader anchors are current
openenv validate .          # OpenEnv packaging check
```

CI ([.github/workflows/ci.yml](.github/workflows/ci.yml)) runs on every push and pull request. It checks the grader anchors, runs the tests, runs inference offline, and runs both OpenEnv validators (on the files and on a live server).

After changing the simulator, a scenario or the adaptive policy, run `python -m ati.grading` and paste its output into `ANCHORS` in [ati/grading.py](ati/grading.py). Then run `python benchmark.py` and update the table above.

---

## Deployment

The server is a plain Python process; there's no container.

- **Hugging Face Spaces:** the front matter at the top of this file configures the Space. Spaces installs `requirements.txt` and runs `python app.py`, which serves the API and dashboard on port 7860. The Gradio SDK is used only as the Python runtime.
- **Render, Railway, Heroku and similar:** the `Procfile` starts `uvicorn` on the platform's `$PORT`. The Python version comes from `.python-version`.
- **Any server:** `pip install -r requirements.txt && python app.py`, under a process manager such as systemd. `ATI_MAX_SESSIONS` caps concurrent WebSocket sessions (default 64).

---

## Project structure

```
adaptive-traffic-intelligence-ati/
├── ati/
│   ├── sim.py            # The simulator (pure Python): rules, reward, metrics
│   ├── scenarios.py      # The three tasks' traffic patterns
│   ├── policies.py       # random, fixed_timer, adaptive (reference)
│   ├── grading.py        # Score calibration and anchors
│   ├── models.py         # OpenEnv action, observation and state models
│   └── environment.py    # OpenEnv Environment wrapper
├── server/
│   ├── app.py            # OpenEnv server + dashboard routes
│   └── static/           # Dashboard (index.html, styles.css, app.js) and site/ (the front page and its screenshots)
├── tasks/                # Task entry points and graders (see openenv.yaml)
├── tests/                # pytest suite
├── app.py                # Entry point for `python app.py` and `uvicorn app:app`
├── client.py             # OpenEnv client (WebSocket)
├── inference.py          # Runs every task with the LLM or adaptive policy
├── benchmark.py          # Reproduces the baseline table
├── openenv.yaml          # OpenEnv manifest, tasks and graders
├── pyproject.toml, uv.lock, requirements.txt, .python-version, Procfile
└── docs/dashboard.png
```

---

## Roadmap

- [ ] Train a DQN or PPO agent and add it to the baselines
- [ ] Measure LLM agents and publish the results
- [ ] Multi-intersection coordination

## Author

**Tanish Gupta**
