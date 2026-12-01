"use strict";

// ---------------------------------------------------------------- constants
const LANE_NAMES = ["North", "South", "East", "West"];
const SVG_NS = "http://www.w3.org/2000/svg";
const CAR = 10;
const PITCH = 13;

const $ = (sel) => document.querySelector(sel);
const stepCount = (n) => `${n} ${n === 1 ? "step" : "steps"}`;
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

const state = {
  ws: null,
  pending: [],
  tasks: {},
  policies: {},
  anchors: {},
  scoreCurve: null,
  task: "steady_flow",
  seed: 0,
  mode: "manual",
  policy: "adaptive",
  obs: null,
  history: [],
  total: 0,
  passed: 0,
  done: false,
  started: false,
  playing: false,
  busy: false,
};

// ---------------------------------------------------------------- URL state
function readUrl() {
  const p = new URLSearchParams(location.search);
  if (p.has("task")) state.task = p.get("task");
  if (p.has("seed") && /^\d+$/.test(p.get("seed"))) state.seed = Number(p.get("seed"));
  if (p.get("mode") === "auto") state.mode = "auto";
  if (p.has("policy")) state.policy = p.get("policy");
}

function writeUrl() {
  const p = new URLSearchParams({ task: state.task, seed: String(state.seed), mode: state.mode });
  if (state.mode === "auto") p.set("policy", state.policy);
  history.replaceState(null, "", `${location.pathname}?${p}`);
}

// ---------------------------------------------------------------- connection
function setConn(text, kind) {
  const el = $("#conn");
  el.textContent = text;
  el.dataset.state = kind;
}

function showError(message) {
  $("#error-text").textContent = message;
  $("#error").hidden = false;
}

function hideError() {
  $("#error").hidden = true;
}

function connect() {
  return new Promise((resolve, reject) => {
    if (state.ws && state.ws.readyState === WebSocket.OPEN) return resolve();
    setConn("Connecting", "busy");
    const proto = location.protocol === "https:" ? "wss" : "ws";
    const ws = new WebSocket(`${proto}://${location.host}/ws`);
    state.ws = ws;

    ws.onopen = () => {
      setConn("Connected", "live");
      hideError();
      resolve();
    };
    ws.onmessage = (event) => {
      const waiter = state.pending.shift();
      if (!waiter) return;
      let msg;
      try {
        msg = JSON.parse(event.data);
      } catch {
        return waiter.reject(new Error("The server sent a message that is not JSON."));
      }
      if (msg.type === "error") waiter.reject(new Error(msg.data?.message || "The server reported an error."));
      else waiter.resolve(msg);
    };
    ws.onclose = () => {
      const wasOpen = state.ws === ws;
      state.pending.splice(0).forEach((w) => w.reject(new Error("Connection closed.")));
      if (!wasOpen) return;
      state.ws = null;
      stopPlaying();
      setConn("Disconnected", "down");
      setControlsEnabled(false);
      showError("Lost the connection to the environment. The episode in progress is gone.");
      reject(new Error("Could not connect to the environment."));
    };
  });
}

function send(type, data) {
  if (!state.ws || state.ws.readyState !== WebSocket.OPEN) {
    return Promise.reject(new Error("Not connected."));
  }
  return new Promise((resolve, reject) => {
    state.pending.push({ resolve, reject });
    state.ws.send(JSON.stringify(data === undefined ? { type } : { type, data }));
  });
}

async function postJson(url, body) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) throw new Error(`${url} answered ${res.status}`);
  return res.json();
}

// ---------------------------------------------------------------- episode flow
async function newEpisode() {
  stopPlaying();
  const seedInput = $("#seed");
  const seed = Number.parseInt(seedInput.value, 10);
  state.seed = Number.isFinite(seed) && seed >= 0 ? seed : 0;
  seedInput.value = String(state.seed);
  writeUrl();

  const btn = $("#new-episode");
  btn.setAttribute("aria-busy", "true");
  btn.disabled = true;
  try {
    await connect();
    const msg = await send("reset", { task: state.task, seed: state.seed });
    state.obs = msg.data.observation;
    state.history = [];
    state.total = 0;
    state.passed = 0;
    state.done = false;
    state.started = true;
    $("#result").hidden = true;
    $("#stage-empty").hidden = true;
    renderAll(null);
    setControlsEnabled(true);
    announce(`New ${state.tasks[state.task]?.title || state.task} episode, seed ${state.seed}.`);
  } catch (err) {
    showError(err.message);
  } finally {
    btn.removeAttribute("aria-busy");
    btn.disabled = false;
  }
}

async function doStep(phase) {
  if (state.busy || state.done || !state.started) return;
  state.busy = true;
  try {
    const msg = await send("step", { phase });
    const obs = msg.data.observation;
    const reward = msg.data.reward ?? 0;
    const hadEmergency = state.obs.emergency_lane >= 0;
    state.obs = obs;
    state.done = Boolean(msg.data.done);
    state.total += reward;
    state.passed += obs.passed;
    state.history.push({
      step: obs.step,
      cars: obs.queues.reduce((a, b) => a + b, 0),
      reward,
      emergencyWaited: obs.emergency_wait > 0,
    });
    renderAll(reward);
    if (!hadEmergency && obs.emergency_lane >= 0) {
      announce(`Emergency vehicle waiting on the ${LANE_NAMES[obs.emergency_lane].toLowerCase()} approach.`);
    }
    updateLiveScore();
    if (state.done) await finish();
  } catch (err) {
    stopPlaying();
    showError(err.message);
  } finally {
    state.busy = false;
  }
}

// Live score, computed here from the published calibration so the dashboard
// doesn't call /api/grade every step. The final score still comes from the server.
function liveScore(task, totalReward, steps) {
  const a = state.anchors[task];
  const curve = state.scoreCurve;
  if (!a || !curve) return null;
  const z = (totalReward / steps - a.random) / (a.adaptive - a.random);
  const k = 2 * Math.log(curve.high / curve.low);
  const s = 1 / (1 + Math.exp(-k * (z - 0.5)));
  return Math.min(Math.max(s, 1e-6), 1 - 1e-6);
}

function updateLiveScore() {
  const steps = state.history.length;
  if (!steps) return;
  const score = liveScore(state.task, state.total, steps);
  $("#stat-score").textContent = score === null ? "n/a" : score.toFixed(3);
}

async function finish() {
  stopPlaying();
  setControlsEnabled(true);
  const [grade, stateMsg] = await Promise.all([
    postJson("/api/grade", { task: state.task, total_reward: state.total, steps: state.history.length }),
    send("state"),
  ]);
  const s = stateMsg.data;
  const score = grade.score;
  $("#result-score").textContent = score.toFixed(3);
  $("#result-verdict").textContent = verdict(score);
  $("#scale-you").style.setProperty("--at", `${(score * 100).toFixed(1)}%`);

  const rows = [
    ["Total reward", Math.round(s.total_reward)],
    ["Cars through", s.total_passed],
    ["Cars turned away", s.total_overflow],
    ["Emergencies cleared", `${s.emergencies_cleared} of ${s.emergencies_seen}`],
    ["Emergency wait", stepCount(s.emergency_wait_total)],
    ["Longest red", stepCount(s.max_red_time)],
  ];
  const dl = $("#result-stats");
  dl.replaceChildren(
    ...rows.map(([label, value]) => {
      const div = document.createElement("div");
      const dt = document.createElement("dt");
      const dd = document.createElement("dd");
      dt.textContent = label;
      dd.textContent = String(value);
      dd.className = "num";
      div.append(dt, dd);
      return div;
    }),
  );
  $("#result").hidden = false;
  announce(`Episode finished. Score ${score.toFixed(3)}, ${verdict(score)}`);
}

function verdict(score) {
  if (score < 0.1) return "below the random policy.";
  if (score < 0.5) return "closer to random than to the adaptive reference.";
  if (score < 0.9) return "closer to the adaptive reference than to random.";
  return "at or above the adaptive reference.";
}

// ---------------------------------------------------------------- autoplay
function setPlaying(on) {
  state.playing = on;
  const btn = $("#play");
  btn.setAttribute("aria-pressed", String(on));
  btn.firstChild.textContent = on ? "Pause " : "Play ";
}

function stopPlaying() {
  if (state.playing) setPlaying(false);
}

async function policyPhase() {
  const o = state.obs;
  const { phase } = await postJson("/api/policy", {
    policy: state.policy,
    seed: state.seed * 1000 + o.step,
    observation: {
      task: o.task,
      queues: o.queues,
      signal: o.signal,
      phase_time: o.phase_time,
      red_time: o.red_time,
      emergency_lane: o.emergency_lane,
      emergency_wait: o.emergency_wait,
      step: o.step,
      max_steps: o.max_steps,
      queue_cap: o.queue_cap,
      capacity: o.capacity,
    },
  });
  return phase;
}

async function policyStep() {
  try {
    await doStep(await policyPhase());
  } catch (err) {
    stopPlaying();
    showError(err.message);
  }
}

async function play() {
  if (!state.started || state.done) await newEpisode();
  if (!state.started) return;
  setPlaying(true);
  while (state.playing && !state.done) {
    const started = performance.now();
    await policyStep();
    const delay = Number($("#speed").value) - (performance.now() - started);
    if (delay > 0) await new Promise((r) => setTimeout(r, delay));
  }
  setPlaying(false);
}

// ---------------------------------------------------------------- rendering
function renderAll(reward) {
  const o = state.obs;
  $("#step-figure").textContent = String(o.step);
  $("#step-max").textContent = String(o.max_steps);
  renderJunction(o);
  renderBoard(o);
  $("#stat-last").textContent = reward === null ? "0" : String(Math.round(reward));
  $("#stat-total").textContent = state.history.length ? String(Math.round(state.total)) : "0";
  $("#stat-passed").textContent = String(state.passed);
  if (!state.history.length) $("#stat-score").textContent = "0";
  renderChart();
}

function svg(tag, attrs, text) {
  const el = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, String(v));
  if (text !== undefined) el.textContent = text;
  return el;
}

function carPosition(lane, k) {
  const row = Math.floor(k / 2);
  const col = k % 2;
  switch (lane) {
    case 0: return [202 + col * 18, 184 - PITCH * (row + 1) + 3];
    case 1: return [248 + col * 18, 296 + PITCH * row + 3];
    case 2: return [296 + PITCH * row + 3, 202 + col * 18];
    default: return [184 - PITCH * (row + 1) + 3, 248 + col * 18];
  }
}

const STOP_LINES = [
  { x: 196, y: 184, w: 42, h: 4 },
  { x: 242, y: 292, w: 42, h: 4 },
  { x: 292, y: 196, w: 4, h: 42 },
  { x: 184, y: 242, w: 4, h: 42 },
];
const EMERGENCY_SPOT = [[206, 158], [252, 300], [300, 206], [158, 252]];
const LABELS = [
  { x: 188, y: 22, anchor: "end" },
  { x: 292, y: 468, anchor: "start" },
  { x: 470, y: 182, anchor: "end" },
  { x: 10, y: 306, anchor: "start" },
];

function renderJunction(o) {
  const root = $("#junction");
  const desc = root.querySelector("desc");
  root.replaceChildren(desc);

  root.append(
    svg("rect", { class: "j-ground", x: 0, y: 0, width: 480, height: 480 }),
    svg("rect", { class: "j-road", x: 190, y: 0, width: 100, height: 480 }),
    svg("rect", { class: "j-road", x: 0, y: 190, width: 480, height: 100 }),
    svg("rect", { class: "j-box", x: 190, y: 190, width: 100, height: 100 }),
  );

  const allRed = o.phase_time === 0;
  const centre = allRed ? "All red" : o.signal === 0 ? "N-S" : "E-W";
  root.append(svg("text", { class: "j-centre", x: 240, y: 240 }, centre));

  for (let lane = 0; lane < 4; lane += 1) {
    const green = !allRed && ((o.signal === 0 && lane < 2) || (o.signal === 1 && lane >= 2));
    const s = STOP_LINES[lane];
    root.append(svg("rect", { class: green ? "j-stop j-stop--go" : "j-stop", x: s.x, y: s.y, width: s.w, height: s.h }));

    const n = o.queues[lane];
    for (let k = 0; k < n; k += 1) {
      const [x, y] = carPosition(lane, k);
      root.append(svg("rect", { class: "j-car", x, y, width: CAR, height: CAR }));
    }

    const l = LABELS[lane];
    const full = n >= o.queue_cap;
    root.append(
      svg("text", { class: "j-label", x: l.x, y: l.y, "text-anchor": l.anchor },
        `${LANE_NAMES[lane]} ${n}${full ? ", full" : ""}`),
    );
  }

  if (o.emergency_lane >= 0) {
    const [x, y] = EMERGENCY_SPOT[o.emergency_lane];
    root.append(svg("rect", { class: "j-emergency", x, y, width: 22, height: 22 }));
  }

  const summary = `${centre} green. Queues: ${o.queues.map((q, i) => `${LANE_NAMES[i]} ${q}`).join(", ")}.`;
  desc.textContent = o.emergency_lane >= 0
    ? `${summary} Emergency vehicle waiting on the ${LANE_NAMES[o.emergency_lane]} approach.`
    : summary;
}

function renderBoard(o) {
  const allRed = o.phase_time === 0;
  $$("#board-body tr").forEach((tr) => {
    const lane = Number(tr.dataset.lane);
    const green = !allRed && ((o.signal === 0 && lane < 2) || (o.signal === 1 && lane >= 2));
    tr.dataset.light = green ? "green" : "red";
    tr.dataset.full = String(o.queues[lane] >= o.queue_cap);
    tr.querySelector(".q").textContent = String(o.queues[lane]);
    tr.querySelector(".w").textContent = o.red_time[lane] ? `${o.red_time[lane]}` : "0";
    tr.querySelector(".s").textContent = green ? "Green" : allRed ? "All red" : "Red";
  });

  const plate = $("#emergency-plate");
  if (o.emergency_lane >= 0) {
    plate.hidden = false;
    $("#emergency-lane").textContent = LANE_NAMES[o.emergency_lane].toLowerCase();
    $("#emergency-wait").textContent = String(o.emergency_wait);
    $("#emergency-wait-unit").textContent = o.emergency_wait === 1 ? "step waiting" : "steps waiting";
  } else {
    plate.hidden = true;
  }
}

function renderChart() {
  const root = $("#chart");
  const W = 640;
  const H = 180;
  const PLOT_H = 160;
  const steps = state.obs ? state.obs.max_steps : 60;
  const data = state.history;
  root.replaceChildren();
  $("#chart-empty").hidden = data.length > 0;

  const max = Math.max(20, Math.ceil(Math.max(0, ...data.map((d) => d.cars)) / 10) * 10);
  const bw = W / steps;
  const y = (v) => PLOT_H - (v / max) * (PLOT_H - 8);

  for (const v of [max / 2, max]) {
    root.append(svg("line", { class: "c-grid", x1: 0, x2: W, y1: y(v), y2: y(v) }));
  }
  root.append(svg("line", { class: "c-axis", x1: 0, x2: W, y1: PLOT_H, y2: PLOT_H }));

  data.forEach((d, i) => {
    const x = i * bw;
    const h = PLOT_H - y(d.cars);
    root.append(svg("rect", { class: "c-bar", x: x + bw * 0.15, y: PLOT_H - h, width: bw * 0.7, height: Math.max(h, 0), "data-i": i }));
    if (d.emergencyWaited) {
      root.append(svg("rect", { class: "c-emergency", x: x + bw * 0.15, y: PLOT_H + 6, width: bw * 0.7, height: 12 }));
    }
    root.append(svg("rect", { class: "c-hit", x, y: 0, width: bw, height: H, "data-i": i }));
  });

  const svgHeight = root.getBoundingClientRect().height || 200;
  for (const [id, v] of [["#chart-ymax", max], ["#chart-ymid", max / 2]]) {
    const label = $(id);
    label.hidden = data.length === 0;
    label.textContent = `${v} cars`;
    label.style.top = `${(y(v) / H) * svgHeight}px`;
  }
  root.setAttribute("aria-label", data.length
    ? `Cars waiting at each of ${data.length} steps; the axis tops out at ${max} cars.`
    : "Cars waiting at each step of the episode.");

  // Table view
  const tbody = $("#chart-rows");
  tbody.replaceChildren(
    ...data.map((d) => {
      const tr = document.createElement("tr");
      for (const [val, cls] of [[d.step, "num"], [d.cars, "num"], [Math.round(d.reward), "num"], [d.emergencyWaited ? "Yes" : "No", ""]]) {
        const td = document.createElement("td");
        td.textContent = String(val);
        if (cls) td.className = cls;
        tr.append(td);
      }
      return tr;
    }),
  );
}

function bindChartHover() {
  const root = $("#chart");
  const tip = $("#tooltip");
  let lastBar = null;
  root.addEventListener("pointermove", (event) => {
    const t = event.target;
    if (!(t instanceof SVGElement) || !t.classList.contains("c-hit")) return;
    const d = state.history[Number(t.dataset.i)];
    if (!d) return;
    if (lastBar) lastBar.classList.remove("c-bar--hover");
    lastBar = root.querySelector(`.c-bar[data-i="${t.dataset.i}"]`);
    if (lastBar) lastBar.classList.add("c-bar--hover");
    tip.innerHTML = "";
    const line1 = document.createElement("div");
    line1.textContent = `Step ${d.step}: `;
    const strong = document.createElement("strong");
    strong.textContent = `${d.cars} cars`;
    line1.append(strong);
    const line2 = document.createElement("div");
    line2.textContent = `Reward ${Math.round(d.reward)}${d.emergencyWaited ? ", emergency waiting" : ""}`;
    tip.append(line1, line2);
    tip.hidden = false;
    const box = root.getBoundingClientRect();
    const x = event.clientX - box.left;
    const flip = x > box.width - 200;
    tip.style.transform = `translate(${flip ? x - tip.offsetWidth - 12 : x + 12}px, 8px)`;
  });
  root.addEventListener("pointerleave", () => {
    tip.hidden = true;
    if (lastBar) lastBar.classList.remove("c-bar--hover");
    lastBar = null;
  });
}

// ---------------------------------------------------------------- controls
function setControlsEnabled(on) {
  const active = on && state.started && !state.done;
  $$("[data-phase]").forEach((b) => { b.disabled = !active; });
  $("#step-once").disabled = !active;
  $("#play").disabled = !on;
}

function announce(text) {
  $("#sr-status").textContent = text;
}

function selectCell(group, attr, value) {
  $$(`${group} [${attr}]`).forEach((b) => b.setAttribute("aria-checked", String(b.getAttribute(attr) === value)));
}

function setTask(task) {
  if (!(task in state.tasks)) task = "steady_flow";
  state.task = task;
  selectCell("#task-cells", "data-task", task);
  $("#task-desc").textContent = state.tasks[task]?.description || "";
  writeUrl();
}

function setPolicy(policy) {
  if (!(policy in state.policies)) policy = "adaptive";
  state.policy = policy;
  selectCell("#policy-cells", "data-policy", policy);
  $("#policy-desc").textContent = state.policies[policy] || "";
  writeUrl();
}

function setMode(mode) {
  state.mode = mode;
  $$("[data-mode]").forEach((b) => b.setAttribute("aria-checked", String(b.dataset.mode === mode)));
  $("#mode-manual").hidden = mode !== "manual";
  $("#mode-auto").hidden = mode !== "auto";
  if (mode === "manual") stopPlaying();
  writeUrl();
}

function bindRadioGroup(container, attr, onPick) {
  const el = $(container);
  el.addEventListener("click", (e) => {
    const btn = e.target.closest(`[${attr}]`);
    if (btn) onPick(btn.getAttribute(attr));
  });
  el.addEventListener("keydown", (e) => {
    if (!["ArrowDown", "ArrowUp", "ArrowLeft", "ArrowRight"].includes(e.key)) return;
    const items = Array.from(el.querySelectorAll(`[${attr}]`));
    const i = items.indexOf(document.activeElement);
    if (i < 0) return;
    e.preventDefault();
    const next = items[(i + (e.key === "ArrowDown" || e.key === "ArrowRight" ? 1 : items.length - 1)) % items.length];
    next.focus();
    onPick(next.getAttribute(attr));
  });
}

function bindEvents() {
  bindRadioGroup("#task-cells", "data-task", (t) => { setTask(t); newEpisode(); });
  bindRadioGroup("#policy-cells", "data-policy", setPolicy);
  bindRadioGroup(".controls .cells:not(.cells--stack)", "data-mode", setMode);

  $("#new-episode").addEventListener("click", newEpisode);
  $("#again").addEventListener("click", newEpisode);
  $("#seed").addEventListener("keydown", (e) => { if (e.key === "Enter") newEpisode(); });
  $$("[data-phase]").forEach((b) => b.addEventListener("click", () => doStep(Number(b.dataset.phase))));
  $("#play").addEventListener("click", () => (state.playing ? stopPlaying() : play()));
  $("#step-once").addEventListener("click", policyStep);
  $("#reconnect").addEventListener("click", async () => {
    hideError();
    try {
      await connect();
      await newEpisode();
    } catch (err) {
      showError(err.message);
    }
  });

  document.addEventListener("keydown", (e) => {
    if (e.target instanceof HTMLElement && e.target.closest("input, select, textarea")) return;
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    const key = e.key.toLowerCase();
    if (key === "n" && !state.playing) doStep(0);
    else if (key === "e" && !state.playing) doStep(1);
    else if (key === " " && state.mode === "auto" && !$("#play").disabled) {
      if (e.target instanceof HTMLElement && e.target.closest("button")) return;
      e.preventDefault();
      state.playing ? stopPlaying() : play();
    }
  });
  bindChartHover();
}

// ---------------------------------------------------------------- start
async function init() {
  readUrl();
  bindEvents();
  setMode(state.mode);
  $("#seed").value = String(state.seed);
  $("#stage-empty").firstElementChild.textContent = "Connecting to the environment";
  renderChart();

  try {
    const res = await fetch("/api/tasks");
    if (!res.ok) throw new Error(`/api/tasks answered ${res.status}`);
    const info = await res.json();
    for (const t of info.tasks) state.tasks[t.name] = t;
    for (const p of info.policies) state.policies[p.name] = p.description;
    state.anchors = info.anchors;
    state.scoreCurve = info.score_curve;
  } catch (err) {
    $("#stage-empty").dataset.state = "error";
    $("#stage-empty").firstElementChild.textContent = "Could not load the scenarios. Reload the page to try again.";
    showError(err.message);
    return;
  }
  setTask(state.task);
  setPolicy(state.policy);
  await newEpisode();
}

init();
