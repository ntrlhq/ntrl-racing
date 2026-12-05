/* NTRL Racing sim UI — talks to the bridge /ws (token in query string). */
"use strict";

const params = new URLSearchParams(location.search);
const wsUrl = params.get("ws") || `ws://${location.host}/ws`;
// token from the query string, or injected into index.html by the bridge
const token = params.get("token") || window.__NTRL_TOKEN__ || "";

const KINDS = ["oval", "kidney", "figure8", "slalom", "random"];
const BENCH = [
  ["oval_a", "oval", 11], ["oval_b", "oval", 23],
  ["kidney_a", "kidney", 7], ["kidney_b", "kidney", 19],
  ["figure8_a", "figure8", 5], ["figure8_b", "figure8", 31],
  ["slalom_a", "slalom", 13], ["slalom_b", "slalom", 29],
];

const canvas = document.getElementById("map");
const ctx = canvas.getContext("2d");

let ws = null;
let scene = null;        // raw SceneDoc from scene_sync
let lap = null;          // scene.lap
let state = null;        // latest state message
let cam = { x: 0, y: 0, zoom: 6 };
let keys = {};
let lastTeleop = { throttle: 0, steer: 0 };

function send(obj) {
  if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(obj));
}

function connect() {
  ws = new WebSocket(`${wsUrl}?token=${encodeURIComponent(token)}`);
  ws.onopen = () => {
    setConn(true);
    send({ type: "hello", scene: "procedural" });
  };
  ws.onclose = () => { setConn(false); setTimeout(connect, 1500); };
  ws.onerror = () => ws.close();
  ws.onmessage = (ev) => {
    let msg;
    try { msg = JSON.parse(ev.data); } catch { return; }
    if (msg.type === "scene_sync") {
      scene = msg.scene;
      lap = scene.lap || null;
      fitCamera();
    } else if (msg.type === "state") {
      state = msg;
      updateHud(msg);
    } else if (msg.type === "event") {
      addEvent(msg.name, msg.detail);
    }
  };
}

function setConn(ok) {
  const el = document.getElementById("conn");
  el.textContent = ok ? "live" : "offline";
  el.className = "pill " + (ok ? "good" : "bad");
}

function addEvent(name, detail) {
  const ul = document.getElementById("events");
  const li = document.createElement("li");
  li.innerHTML = `<b>${name}</b> ${detail ?? ""}`;
  ul.prepend(li);
  while (ul.children.length > 40) ul.lastChild.remove();
}

/* ---------- HUD ---------- */

function fmt(t) { return t == null ? "–" : t.toFixed(2) + "s"; }

function updateHud(s) {
  const ego = s.ego || {};
  document.getElementById("hud-speed").textContent = (ego.vx ?? 0).toFixed(1);
  document.getElementById("hud-mode").textContent = s.mode;
  document.getElementById("hud-drive").textContent = s.driving ? (s.control_source || "") : "";
  const lp = s.lap;
  if (lp) {
    document.getElementById("hud-lap").textContent = fmt(lp.lap_t);
    document.getElementById("hud-best").textContent = fmt(lp.best);
    document.getElementById("progfill").style.width = `${Math.min(100, (lp.progress ?? 0) * 100)}%`;
  }
  const th = (s.thinking && s.thinking.summary) || "";
  document.getElementById("thinking").textContent = th;
  document.querySelectorAll(".btn.mode[data-mode]").forEach((b) =>
    b.classList.toggle("active", b.dataset.mode === s.mode));
  const count = s.ugv_count || 1;
  document.querySelectorAll(".ugv-btn[data-count]").forEach((b) =>
    b.classList.toggle("active", Number(b.dataset.count) === count));
  updateStandings(s.ugvs || []);
}

function updateStandings(ugvs) {
  const el = document.getElementById("standings");
  if (!el) return;
  if (!ugvs || ugvs.length <= 1) {
    el.classList.add("hidden");
    return;
  }
  el.classList.remove("hidden");
  const ranked = [...ugvs].sort((a, b) =>
    ((b.laps || 0) + (b.progress || 0)) - ((a.laps || 0) + (a.progress || 0)));
  el.innerHTML =
    `<div class="st-title">Standings (${ugvs.length} UGVs)</div>` +
    ranked.map((u, idx) => {
      const label = (u.id || `ugv_${idx + 1}`).toUpperCase().replace("_", "");
      const lapNo = (u.laps || 0) + 1;
      const spd = (u.vx ?? 0).toFixed(1) + "m/s";
      const best = u.best != null ? u.best.toFixed(1) + "s" : "–";
      return `<div class="st-row">` +
        `<span class="st-pos">P${idx + 1}</span>` +
        `<span class="st-dot" style="background:${u.color || "#ffd23f"}"></span>` +
        `<span class="st-id">${label}</span>` +
        `<span class="st-lap">L${lapNo}</span>` +
        `<span class="st-spd">${spd}</span>` +
        `<span class="st-best">${best}</span>` +
      `</div>`;
    }).join("");
}

/* ---------- controls ---------- */

document.getElementById("gen").onclick = () => {
  const seedRaw = document.getElementById("seed").value;
  const seed = seedRaw ? parseInt(seedRaw, 10) : null;
  send({ type: "generate_track", kind: currentKind(), seed });
};

// general UGV work site: procedural wilds + summon work goal (no laps)
document.getElementById("worksite").onclick = () => {
  const seedRaw = document.getElementById("seed").value;
  send({ type: "generate_world", seed: seedRaw ? parseInt(seedRaw, 10) : null });
};

const kindsEl = document.getElementById("kinds");
function currentKind() {
  return kindsEl.querySelector(".btn.active")?.dataset.kind || "oval";
}
for (const k of KINDS) {
  const b = document.createElement("button");
  b.className = "btn kind" + (k === "oval" ? " active" : "");
  b.dataset.kind = k;
  b.textContent = k;
  b.onclick = () => {
    kindsEl.querySelectorAll(".btn").forEach((x) => x.classList.remove("active"));
    b.classList.add("active");
    const seedRaw = document.getElementById("seed").value;
    send({ type: "generate_track", kind: k, seed: seedRaw ? parseInt(seedRaw, 10) : null });
  };
  kindsEl.appendChild(b);
}

const benchEl = document.getElementById("bench");
for (const [name, kind, seed] of BENCH) {
  const b = document.createElement("button");
  b.textContent = name;
  b.title = `${kind} #${seed}`;
  b.onclick = () => send({ type: "generate_track", kind, seed });
  benchEl.appendChild(b);
}

document.getElementById("start").onclick = () => send({ type: "start" });
document.getElementById("stop").onclick = () => { send({ type: "stop" }); keys = {}; };
document.querySelectorAll(".btn.mode[data-mode]").forEach((b) => {
  b.onclick = () => send({ type: "set_mode", mode: b.dataset.mode });
});
document.querySelectorAll(".ugv-btn[data-count]").forEach((b) => {
  b.onclick = () => send({ type: "set_ugv_count", count: Number(b.dataset.count) });
});
document.getElementById("autotrain").onclick = () => send({ type: "auto_train_start", episodes: 10, max_episode_sec: 60 });
document.getElementById("curriculum").onclick = () => send({ type: "pilot_curriculum_start", episodes: 10, max_episode_sec: 60 });

const speedEl = document.getElementById("speed");
speedEl.oninput = () => {
  document.getElementById("speedv").textContent = `${speedEl.value}×`;
  send({ type: "sim_speed", factor: Number(speedEl.value) });
};

/* keyboard teleop */
addEventListener("keydown", (e) => {
  if (e.target.tagName === "INPUT") return;
  keys[e.key.toLowerCase()] = true;
  if (e.key === " ") { send({ type: "stop" }); keys = {}; e.preventDefault(); }
  pushTeleop();
});
addEventListener("keyup", (e) => { keys[e.key.toLowerCase()] = false; pushTeleop(); });

function pushTeleop() {
  const up = keys["w"] || keys["arrowup"], down = keys["s"] || keys["arrowdown"];
  const left = keys["a"] || keys["arrowleft"], right = keys["d"] || keys["arrowright"];
  const t = { throttle: (up ? 1 : 0) + (down ? -1 : 0), steer: (left ? 1 : 0) + (right ? -1 : 0) };
  if (t.throttle !== lastTeleop.throttle || t.steer !== lastTeleop.steer) {
    lastTeleop = t;
    send({ type: "teleop", throttle: t.throttle, steer: t.steer });
  }
}

/* click to summon */
canvas.addEventListener("click", (e) => {
  if (!state || state.mode !== "summon" || !scene) return;
  const p = screenToWorld(e.offsetX, e.offsetY);
  send({ type: "summon_goal", x: p.x, y: p.y });
});

/* ---------- rendering ---------- */

function resize() {
  canvas.width = canvas.clientWidth * devicePixelRatio;
  canvas.height = canvas.clientHeight * devicePixelRatio;
}
addEventListener("resize", resize);

function sceneBounds() {
  const size = (scene.meta && scene.meta.size) || [80, 80];
  return { w: size[0], h: size[1] };
}

function fitCamera() {
  if (!scene) return;
  const { w, h } = sceneBounds();
  cam.x = w / 2; cam.y = h / 2;
  cam.zoom = Math.min(canvas.clientWidth / (w + 10), canvas.clientHeight / (h + 10));
}

function screenToWorld(sx, sy) {
  const r = canvas.getBoundingClientRect();
  return {
    x: cam.x + (sx - r.width / 2) / cam.zoom,
    y: cam.y + (sy - r.height / 2) / cam.zoom,
  };
}

function draw() {
  requestAnimationFrame(draw);
  resize();
  ctx.setTransform(devicePixelRatio, 0, 0, devicePixelRatio, 0, 0);
  ctx.clearRect(0, 0, canvas.clientWidth, canvas.clientHeight);
  if (!scene) {
    ctx.fillStyle = "#8b96ad";
    ctx.font = "14px ui-monospace, monospace";
    ctx.fillText("connecting… generate a track to start", 20, 30);
    return;
  }
  const { w, h } = sceneBounds();
  // follow ego smoothly, zoom out with speed
  const ego = state && state.ego;
  if (ego) {
    cam.x += (ego.x - cam.x) * 0.12;
    cam.y += (ego.y - cam.y) * 0.12;
    const targetZoom = Math.min(canvas.clientWidth / (w + 10), canvas.clientHeight / (h + 10)) * (1 + Math.min(2, Math.abs(ego.vx ?? 0) / 6));
    cam.zoom += (Math.max(4, targetZoom) - cam.zoom) * 0.05;
  }
  ctx.save();
  ctx.translate(canvas.clientWidth / 2, canvas.clientHeight / 2);
  ctx.scale(cam.zoom, cam.zoom);
  ctx.translate(-cam.x, -cam.y);

  // grass
  ctx.fillStyle = "#101a12";
  ctx.fillRect(0, 0, w, h);
  ctx.strokeStyle = "rgba(255,255,255,0.03)";
  for (let x = 0; x < w; x += 8) { ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, h); ctx.stroke(); }
  for (let y = 0; y < h; y += 8) { ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke(); }

  // track ribbon from lap centerline
  if (lap && lap.centerline && lap.centerline.length > 2) {
    const hw = lap.half_width || 3;
    const pts = lap.centerline;
    ctx.lineJoin = "round"; ctx.lineCap = "round";
    ctx.beginPath();
    pts.forEach((p, i) => (i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1])));
    ctx.closePath();
    ctx.strokeStyle = "#2a2f3a"; ctx.lineWidth = hw * 2 + 1.2; ctx.stroke();   // curb bed
    ctx.strokeStyle = "#3a4150"; ctx.lineWidth = hw * 2; ctx.stroke();        // asphalt
    ctx.strokeStyle = "rgba(255,255,255,0.25)"; ctx.lineWidth = 0.15; ctx.setLineDash([1.2, 1.2]); ctx.stroke(); // center dashes
    ctx.setLineDash([]);
    // start/finish line
    const p0 = pts[0], p1 = pts[1];
    const th = Math.atan2(p1[1] - p0[1], p1[0] - p0[0]);
    ctx.save();
    ctx.translate(p0[0], p0[1]); ctx.rotate(th);
    for (let i = -Math.floor(hw / 0.5); i <= Math.floor(hw / 0.5); i++) {
      ctx.fillStyle = i % 2 ? "#e8edf7" : "#111";
      ctx.fillRect(-0.25, i * 0.5, 0.5, 0.5);
    }
    ctx.restore();
  }

  // roads (lane graph) faint
  ctx.strokeStyle = "rgba(255,210,63,0.10)";
  for (const r of scene.roads || []) {
    const p = r.pose, len = r.length || 5;
    ctx.beginPath();
    ctx.moveTo(p.x, p.y);
    ctx.lineTo(p.x + Math.cos(p.theta) * len, p.y + Math.sin(p.theta) * len);
    ctx.lineWidth = 0.2; ctx.stroke();
  }

  // props
  for (const pr of scene.props || []) {
    const p = pr.pose, k = pr.kind, s = pr.scale || 1;
    if (k === "cone") {
      ctx.fillStyle = "#ff7a1a";
      ctx.beginPath(); ctx.arc(p.x, p.y, 0.25 * s, 0, 7); ctx.fill();
    } else if (k === "barrier") {
      ctx.save(); ctx.translate(p.x, p.y); ctx.rotate(p.theta || 0);
      ctx.fillStyle = "#d23c3c"; ctx.fillRect(-0.8 * s, -0.2 * s, 1.6 * s, 0.4 * s);
      ctx.restore();
    } else if (k === "tree") {
      ctx.fillStyle = "#1d4026";
      ctx.beginPath(); ctx.arc(p.x, p.y, 0.7 * s, 0, 7); ctx.fill();
      ctx.fillStyle = "#2c5c38";
      ctx.beginPath(); ctx.arc(p.x - 0.15 * s, p.y - 0.15 * s, 0.45 * s, 0, 7); ctx.fill();
    } else if (k === "rock") {
      ctx.fillStyle = "#4b5563";
      ctx.beginPath(); ctx.arc(p.x, p.y, 0.4 * s, 0, 7); ctx.fill();
    } else if (k === "barrel") {
      ctx.fillStyle = "#e0a020";
      ctx.beginPath(); ctx.arc(p.x, p.y, 0.35 * s, 0, 7); ctx.fill();
    } else {
      ctx.fillStyle = "#5b6472";
      ctx.beginPath(); ctx.arc(p.x, p.y, 0.3 * s, 0, 7); ctx.fill();
    }
  }

  // guide path (soft-nav corridor)
  if (state && state.guide_path && state.guide_path.length > 1) {
    ctx.strokeStyle = "rgba(255,210,63,0.55)";
    ctx.lineWidth = 0.25; ctx.setLineDash([0.8, 0.8]);
    ctx.beginPath();
    state.guide_path.forEach((p, i) => (i ? ctx.lineTo(p.x, p.y) : ctx.moveTo(p.x, p.y)));
    ctx.stroke(); ctx.setLineDash([]);
  }

  // instinct path dots (all UGVs)
  const ugvs = (state && state.ugvs && state.ugvs.length)
    ? state.ugvs
    : (ego ? [{ id: "ugv_1", color: "#ffd23f", is_ego: true, x: ego.x, y: ego.y, theta: ego.theta, path: state.path_dots || [] }] : []);
  for (const u of ugvs) {
    const pd = u.path || [];
    if (!pd.length) continue;
    const c = Math.cos(u.theta), s = Math.sin(u.theta);
    pd.forEach((d, i) => {
      const wx = u.x + c * d.x - s * d.y;
      const wy = u.y + s * d.x + c * d.y;
      const alpha = (u.is_ego ? 0.9 : 0.48) - (i / pd.length) * (u.is_ego ? 0.7 : 0.35);
      ctx.fillStyle = u.is_ego ? `rgba(74,222,128,${alpha})` : hexAlpha(u.color || "#38bdf8", alpha);
      ctx.beginPath(); ctx.arc(wx, wy, u.is_ego ? 0.22 : 0.16, 0, 7); ctx.fill();
    });
  }

  // summon goal
  if (state && state.summon_goal) {
    const g = state.summon_goal;
    ctx.strokeStyle = "#ffd23f"; ctx.lineWidth = 0.2;
    ctx.beginPath(); ctx.arc(g.x, g.y, 1.0, 0, 7); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(g.x - 1.4, g.y); ctx.lineTo(g.x + 1.4, g.y);
    ctx.moveTo(g.x, g.y - 1.4); ctx.lineTo(g.x, g.y + 1.4); ctx.stroke();
  }

  // draw all UGVs (rivals first, ego on top)
  for (const u of [...ugvs].reverse()) {
    drawCar(u, ugvs.length > 1);
  }

  ctx.restore();
}

function drawCar(u, showTag) {
  ctx.save();
  ctx.translate(u.x, u.y); ctx.rotate(u.theta);
  ctx.fillStyle = u.color || "#ffd23f";
  ctx.strokeStyle = "#111"; ctx.lineWidth = 0.12;
  roundRect(-0.55, -0.3, 1.1, 0.6, 0.14); ctx.fill(); ctx.stroke();
  ctx.fillStyle = "rgba(255,255,255,0.75)";
  ctx.fillRect(0.32, -0.18, 0.14, 0.36);
  ctx.fillStyle = "#111";
  ctx.fillRect(-0.42, -0.34, 0.22, 0.16); ctx.fillRect(-0.42, 0.18, 0.22, 0.16);
  ctx.fillRect(0.22, -0.34, 0.22, 0.16); ctx.fillRect(0.22, 0.18, 0.22, 0.16);
  ctx.restore();
  if (showTag) {
    const num = (u.id || "1").replace(/[^0-9]/g, "") || "1";
    ctx.save();
    ctx.font = "bold 0.7px ui-monospace, monospace";
    ctx.textAlign = "center";
    ctx.fillStyle = u.color || "#ffd23f";
    ctx.fillText(`#${num}`, u.x, u.y - 0.75);
    ctx.restore();
  }
}

function hexAlpha(hex, a) {
  const m = /^#?([0-9a-f]{6})$/i.exec(hex || "");
  if (!m) return `rgba(56,189,248,${a})`;
  const n = parseInt(m[1], 16);
  return `rgba(${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},${a})`;
}

function roundRect(x, y, w, h, r) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r);
  ctx.arcTo(x, y, x + w, y, r);
  ctx.closePath();
}

/* ---------- ego camera ----------
 * Up-track ego-centric top-down camera (128x128, 16m x 16m, ego at (64, 105),
 * +fwd UP, +left LEFT) matching canopy/sense/camera.py pixel-for-pixel.
 * Rendered into #egocam so the user sees the exact CNN input AND streamed over /ws. */
const camCanvas = document.getElementById("egocam") || document.createElement("canvas");
camCanvas.width = 128; camCanvas.height = 128;
const camCtx = camCanvas.getContext("2d");
let camOn = true;
let lastCamSent = 0;

function sendEgoFrame() {
  if (!camOn || !state || !state.ego || !scene) return;
  const now = performance.now();
  if (now - lastCamSent < 100) return;  // 10 Hz
  lastCamSent = now;
  const ego = state.ego;
  const W = 128, H = 128, u0 = W * 0.5, v0 = H * 0.82;
  const pxPerM = W / 16.0;  // 8 px/m -> 16m x 16m window (13.1m ahead, 2.9m behind)
  const ex = ego.x, ey = ego.y, th = ego.theta ?? 0;
  const c = Math.cos(th), s = Math.sin(th);

  camCtx.setTransform(1, 0, 0, 1, 0, 0);
  camCtx.fillStyle = "#101a12";
  camCtx.fillRect(0, 0, W, H);
  camCtx.save();
  camCtx.setTransform(
    pxPerM * s,
    -pxPerM * c,
    -pxPerM * c,
    -pxPerM * s,
    u0 - pxPerM * (s * ex - c * ey),
    v0 + pxPerM * (c * ex + s * ey),
  );

  // Track curbs + asphalt ribbon
  if (lap && lap.centerline && lap.centerline.length > 2) {
    const hw = lap.half_width || 3.2;
    camCtx.lineJoin = "round"; camCtx.lineCap = "round";
    camCtx.beginPath();
    lap.centerline.forEach((p, i) => (i ? camCtx.lineTo(p[0], p[1]) : camCtx.moveTo(p[0], p[1])));
    camCtx.closePath();
    camCtx.strokeStyle = "#646e80"; camCtx.lineWidth = hw * 2 + 0.7; camCtx.stroke();
    camCtx.strokeStyle = "#3a4150"; camCtx.lineWidth = hw * 2; camCtx.stroke();
  }

  // Static props
  for (const pr of scene.props || []) {
    const p = pr.pose, k = pr.kind, sc = pr.scale || 1;
    if (k === "cone") {
      camCtx.fillStyle = "#ff7a1a";
      camCtx.beginPath(); camCtx.arc(p.x, p.y, Math.max(0.28, 0.25 * sc), 0, 7); camCtx.fill();
    } else if (k === "barrier") {
      camCtx.save(); camCtx.translate(p.x, p.y); camCtx.rotate(p.theta || 0);
      camCtx.fillStyle = "#d23c3c"; camCtx.fillRect(-0.8 * sc, -0.22 * sc, 1.6 * sc, 0.44 * sc);
      camCtx.restore();
    } else if (k === "tree") {
      camCtx.fillStyle = "#2c5c38";
      camCtx.beginPath(); camCtx.arc(p.x, p.y, 0.7 * sc, 0, 7); camCtx.fill();
    } else if (k === "rock") {
      camCtx.fillStyle = "#767a82";
      camCtx.beginPath(); camCtx.arc(p.x, p.y, 0.45 * sc, 0, 7); camCtx.fill();
    } else if (k === "barrel") {
      camCtx.fillStyle = "#e0a020";
      camCtx.beginPath(); camCtx.arc(p.x, p.y, 0.35 * sc, 0, 7); camCtx.fill();
    }
  }

  // Rival UGVs in ego camera (sky blue #38bdf8 matching camera.py)
  for (const u of (state.ugvs || [])) {
    if (u.is_ego) continue;
    camCtx.save();
    camCtx.translate(u.x, u.y); camCtx.rotate(u.theta || 0);
    camCtx.fillStyle = "#38bdf8";
    camCtx.fillRect(-0.55, -0.32, 1.1, 0.64);
    camCtx.restore();
  }
  camCtx.restore();

  // Ego UGV upright at (u0, v0)
  camCtx.fillStyle = "#ffd23f";
  camCtx.fillRect(u0 - 0.30 * pxPerM, v0 - 0.55 * pxPerM, 0.60 * pxPerM, 1.10 * pxPerM);

  try {
    const url = camCanvas.toDataURL("image/jpeg", 0.75);
    send({ type: "ego_frame", jpeg_b64: url.split(",")[1] });
  } catch { /* canvas tainted or busy — skip frame */ }
}

setInterval(sendEgoFrame, 100);

connect();
draw();
