import { initArchitectureDiagram } from "./arch-diagram.js";
import { DEMO_SESSION, FUSER_SCENARIOS } from "./demo-data.js";
import { EventFuser } from "./fuser.js";

// --- Elements ---
const visionCanvas = document.getElementById("vision-canvas");
const vctx = visionCanvas.getContext("2d");
const weightCanvas = document.getElementById("weight-chart");
const wctx = weightCanvas.getContext("2d");

const btnPlayPause = document.getElementById("btn-play-pause");
const btnReset = document.getElementById("btn-reset");
const scrubber = document.getElementById("timeline-scrubber");
const speedSelect = document.getElementById("playback-speed");
const timeReadout = document.getElementById("demo-time-readout");
const confirmedBadge = document.getElementById("confirmed-count-badge");

const kpiFill = document.getElementById("kpi-fill");
const fillGaugeBar = document.getElementById("fill-gauge-bar");
const kpiWeight = document.getElementById("kpi-weight");
const kpiWeightStatus = document.getElementById("kpi-weight-status");
const kpiTracks = document.getElementById("kpi-tracks");
const classCountsEl = document.getElementById("class-counts");
const eventLogBody = document.getElementById("event-log-body");

// EventFuser playground elements
const sliderMinWeight = document.getElementById("slider-min-weight");
const sliderMaxGap = document.getElementById("slider-max-gap");
const valMinWeight = document.getElementById("val-min-weight");
const valMaxGap = document.getElementById("val-max-gap");
const fuserSummary = document.getElementById("fuser-summary");
const fuserScenariosEl = document.getElementById("fuser-scenarios");

// ONNX slot preview elements
const btnUpload = document.getElementById("btn-upload-preview");
const imageUpload = document.getElementById("image-upload");
const uploadedPreview = document.getElementById("uploaded-preview");
const onnxStatus = document.getElementById("onnx-status");

// --- Demo Playback State ---
let currentTime = 0;
let playing = true;
let playbackRate = 1.0;
let lastFrameTs = null;

function lerp(a, b, t) {
  return a + (b - a) * t;
}

function getActiveTracks(t) {
  const active = [];
  for (const tr of DEMO_SESSION.tracks) {
    if (t >= tr.start_s && t <= tr.end_s) {
      const progress = Math.min(1, Math.max(0, (t - tr.start_s) / (tr.end_s - tr.start_s)));
      const eased = 1 - Math.pow(1 - progress, 2);
      const cx = lerp(tr.startPos[0], tr.endPos[0], eased);
      const cy = lerp(tr.startPos[1], tr.endPos[1], eased);
      active.push({ ...tr, cx, cy, progress });
    }
  }
  return active;
}

/**
 * Recompute confirmed WasteEvents deterministically up to timestamp t
 * using the exact EventFuser rules.
 */
function computeFusedEventsUpTo(t) {
  const fuser = new EventFuser({
    minWeightDeltaG: DEMO_SESSION.min_weight_delta_g,
    maxTimeGapS: DEMO_SESSION.max_time_gap_s,
  });
  const usedReadings = new Set();
  const confirmed = [];

  const pastReadings = DEMO_SESSION.sensor_readings
    .map((r, idx) => ({ ...r, idx }))
    .filter((r) => r.timestamp_s <= t);

  for (const r of pastReadings) {
    if (usedReadings.has(r.idx)) continue;
    // Pick closest active or recently visible track
    const candidates = DEMO_SESSION.tracks
      .filter((tr) => tr.start_s <= r.timestamp_s)
      .map((tr) => {
        const clampedT = Math.min(tr.end_s, Math.max(tr.start_s, r.timestamp_s));
        return { tr, gap: Math.abs(r.timestamp_s - clampedT), clampedT };
      })
      .sort((a, b) => a.gap - b.gap);

    for (const c of candidates) {
      const { event } = fuser.evaluate(
        {
          track_id: c.tr.track_id,
          label: c.tr.label,
          confidence: c.tr.confidence,
          timestamp_s: c.clampedT,
        },
        r
      );
      if (event) {
        usedReadings.add(r.idx);
        confirmed.push(event);
        break;
      }
    }
  }
  return confirmed;
}

function drawMaskPolygon(ctx, shape, w, h) {
  ctx.beginPath();
  if (shape === "bottle") {
    const nw = w * 0.36;
    const nh = h * 0.22;
    ctx.moveTo(-nw / 2, -h / 2);
    ctx.lineTo(nw / 2, -h / 2);
    ctx.lineTo(nw / 2, -h / 2 + nh);
    ctx.lineTo(w / 2, -h / 2 + nh * 1.5);
    ctx.lineTo(w / 2, h / 2);
    ctx.lineTo(-w / 2, h / 2);
    ctx.lineTo(-w / 2, -h / 2 + nh * 1.5);
    ctx.lineTo(-nw / 2, -h / 2 + nh);
  } else if (shape === "can") {
    ctx.roundRect(-w / 2, -h / 2, w, h, 14);
  } else if (shape === "bolt") {
    ctx.moveTo(-w * 0.45, -h / 2);
    ctx.lineTo(w * 0.45, -h / 2);
    ctx.lineTo(w * 0.45, -h * 0.18);
    ctx.lineTo(w * 0.22, -h * 0.18);
    ctx.lineTo(w * 0.22, h / 2);
    ctx.lineTo(-w * 0.22, h / 2);
    ctx.lineTo(-w * 0.22, -h * 0.18);
    ctx.lineTo(-w * 0.45, -h * 0.18);
  } else if (shape === "nail") {
    ctx.moveTo(-w * 0.48, -h / 2);
    ctx.lineTo(w * 0.48, -h / 2);
    ctx.lineTo(w * 0.48, -h * 0.36);
    ctx.lineTo(w * 0.16, -h * 0.36);
    ctx.lineTo(w * 0.1, h * 0.38);
    ctx.lineTo(0, h / 2);
    ctx.lineTo(-w * 0.1, h * 0.38);
    ctx.lineTo(-w * 0.16, -h * 0.36);
    ctx.lineTo(-w * 0.48, -h * 0.36);
  } else {
    ctx.ellipse(0, 0, w / 2, h / 2, 0, 0, Math.PI * 2);
  }
  ctx.closePath();
}

function drawVisionFrame(t, activeTracks) {
  const W = visionCanvas.width;
  const H = visionCanvas.height;
  vctx.clearRect(0, 0, W, H);

  // Subtle bin chute interior grid
  const grad = vctx.createLinearGradient(0, 0, 0, H);
  grad.addColorStop(0, "#101726");
  grad.addColorStop(1, "#090d14");
  vctx.fillStyle = grad;
  vctx.fillRect(0, 0, W, H);

  vctx.strokeStyle = "rgba(148, 163, 184, 0.08)";
  vctx.lineWidth = 1;
  for (let x = 40; x < W; x += 40) {
    vctx.beginPath();
    vctx.moveTo(x, 0);
    vctx.lineTo(x, H);
    vctx.stroke();
  }
  for (let y = 40; y < H; y += 40) {
    vctx.beginPath();
    vctx.moveTo(0, y);
    vctx.lineTo(W, y);
    vctx.stroke();
  }

  // Drop-zone guide
  vctx.strokeStyle = "rgba(56, 189, 248, 0.28)";
  vctx.setLineDash([6, 6]);
  vctx.strokeRect(70, 26, W - 140, H - 52);
  vctx.setLineDash([]);
  vctx.fillStyle = "rgba(148, 163, 184, 0.55)";
  vctx.font = "11px JetBrains Mono, monospace";
  vctx.fillText("BIN CHUTE ROI (FIXED CAMERA)", 82, 44);

  // Draw active tracked instances (mask + contour + box + BoT-SORT ID)
  for (const tr of activeTracks) {
    const color = DEMO_SESSION.class_colors[tr.label] || "#38bdf8";
    const [w, h] = tr.size;

    vctx.save();
    vctx.translate(tr.cx, tr.cy);
    vctx.rotate(tr.angle);
    drawMaskPolygon(vctx, tr.shape, w, h);
    vctx.fillStyle = `${color}55`;
    vctx.fill();
    vctx.lineWidth = 2;
    vctx.strokeStyle = color;
    vctx.stroke();
    vctx.restore();

    // Axis-aligned bounding box around rotated shape
    const cos = Math.abs(Math.cos(tr.angle));
    const sin = Math.abs(Math.sin(tr.angle));
    const bw = w * cos + h * sin;
    const bh = h * cos + w * sin;
    const x1 = tr.cx - bw / 2;
    const y1 = tr.cy - bh / 2;

    vctx.strokeStyle = color;
    vctx.lineWidth = 1.6;
    vctx.strokeRect(x1, y1, bw, bh);

    // Label pill
    const tag = `ID#${tr.track_id} ${tr.label} ${(tr.confidence * 100).toFixed(0)}%`;
    vctx.font = "bold 11px JetBrains Mono, monospace";
    const tw = vctx.measureText(tag).width + 10;
    const ty = Math.max(20, y1 - 6);
    vctx.fillStyle = color;
    vctx.fillRect(x1, ty - 14, tw, 17);
    vctx.fillStyle = "#04101a";
    vctx.fillText(tag, x1 + 5, ty - 2);
  }

  // Watermark status in corner
  vctx.fillStyle = "rgba(245, 158, 11, 0.85)";
  vctx.font = "11px JetBrains Mono, monospace";
  vctx.fillText("SIMULATED REPLAY · EMOv2-5M + BoT-SORT SCHEMA", 14, H - 12);
}

function drawWeightChart(t) {
  const W = weightCanvas.width;
  const H = weightCanvas.height;
  wctx.clearRect(0, 0, W, H);
  wctx.fillStyle = "#0a0f1a";
  wctx.fillRect(0, 0, W, H);

  const maxW = 160;
  const padX = 8;
  const padY = 12;

  // Threshold dashed line (5g)
  const thrY = H - padY - (DEMO_SESSION.min_weight_delta_g / maxW) * (H - 2 * padY);
  wctx.strokeStyle = "rgba(245, 158, 11, 0.5)";
  wctx.setLineDash([4, 4]);
  wctx.beginPath();
  wctx.moveTo(padX, thrY);
  wctx.lineTo(W - padX, thrY);
  wctx.stroke();
  wctx.setLineDash([]);

  // Continuous simulated load-cell waveform with Gaussian spikes
  wctx.strokeStyle = "#38bdf8";
  wctx.lineWidth = 2;
  wctx.beginPath();
  const samples = 160;
  for (let i = 0; i <= samples; i++) {
    const st = (i / samples) * DEMO_SESSION.duration_s;
    let val = 0.4 * Math.sin(st * 7.3) + 0.4;
    for (const r of DEMO_SESSION.sensor_readings) {
      const dt = st - r.timestamp_s;
      val += r.weight_delta_g * Math.exp(-(dt * dt) / 0.045);
    }
    const x = padX + (st / DEMO_SESSION.duration_s) * (W - 2 * padX);
    const y = H - padY - (Math.min(maxW, val) / maxW) * (H - 2 * padY);
    if (i === 0) wctx.moveTo(x, y);
    else wctx.lineTo(x, y);
  }
  wctx.stroke();

  // Playhead cursor
  const px = padX + (t / DEMO_SESSION.duration_s) * (W - 2 * padX);
  wctx.strokeStyle = "#34d399";
  wctx.lineWidth = 1.5;
  wctx.beginPath();
  wctx.moveTo(px, 4);
  wctx.lineTo(px, H - 4);
  wctx.stroke();
}

function renderDashboard(t) {
  const activeTracks = getActiveTracks(t);
  const confirmed = computeFusedEventsUpTo(t);

  drawVisionFrame(t, activeTracks);
  drawWeightChart(t);

  timeReadout.textContent = `t = ${t.toFixed(2)} s`;
  scrubber.value = t.toFixed(2);
  kpiTracks.textContent = String(activeTracks.length);
  confirmedBadge.textContent = `${confirmed.length} confirmed event${confirmed.length === 1 ? "" : "s"}`;

  // Latest fill level from readings <= t
  const pastReadings = DEMO_SESSION.sensor_readings.filter((r) => r.timestamp_s <= t);
  const latest = pastReadings.length ? pastReadings[pastReadings.length - 1] : null;
  const fillPct = latest ? latest.fill_level_pct : DEMO_SESSION.baseline_fill_pct;
  kpiFill.textContent = `${fillPct}%`;
  fillGaugeBar.style.width = `${fillPct}%`;
  if (fillPct >= 80) {
    fillGaugeBar.style.background = "linear-gradient(90deg, #f59e0b, #f87171)";
  } else if (fillPct >= 50) {
    fillGaugeBar.style.background = "linear-gradient(90deg, #38bdf8, #f59e0b)";
  } else {
    fillGaugeBar.style.background = "linear-gradient(90deg, #34d399, #38bdf8)";
  }

  // Highlight recent weight spike within 0.6s
  const activeSpike = DEMO_SESSION.sensor_readings.find(
    (r) => Math.abs(r.timestamp_s - t) <= 0.55
  );
  if (activeSpike) {
    kpiWeight.textContent = `+${activeSpike.weight_delta_g.toFixed(1)} g`;
    kpiWeightStatus.textContent =
      activeSpike.weight_delta_g >= DEMO_SESSION.min_weight_delta_g
        ? "Confirmed spike"
        : "Below threshold (noise)";
  } else {
    kpiWeight.textContent = "+0.0 g";
    kpiWeightStatus.textContent = "Idle load cell";
  }

  // Per-class counters
  const counts = {};
  for (const ev of confirmed) {
    counts[ev.label] = (counts[ev.label] || 0) + 1;
  }
  const countKeys = Object.keys(counts);
  classCountsEl.innerHTML = countKeys.length
    ? countKeys
        .map((k) => `<span class="count-chip">${k}: <strong>${counts[k]}</strong></span>`)
        .join("")
    : `<span class="count-chip muted">No confirmed items yet</span>`;

  // Confirmed event table
  if (!confirmed.length) {
    eventLogBody.innerHTML =
      '<tr><td colspan="6" class="empty-cell">Waiting for confirmed drop event…</td></tr>';
  } else {
    eventLogBody.innerHTML = confirmed
      .slice()
      .reverse()
      .map(
        (ev) => `
      <tr>
        <td class="mono">${ev.timestamp_s.toFixed(2)}s</td>
        <td class="mono">#${ev.track_id}</td>
        <td><strong>${ev.label}</strong></td>
        <td class="mono">+${ev.weight_delta_g.toFixed(1)} g</td>
        <td class="mono">${ev.fill_level_pct}%</td>
        <td><span class="badge badge-warn">${ev.sensor_source}</span></td>
      </tr>`
      )
      .join("");
  }
}

function tick(ts) {
  if (lastFrameTs === null) lastFrameTs = ts;
  const dt = (ts - lastFrameTs) / 1000;
  lastFrameTs = ts;

  if (playing) {
    currentTime += dt * playbackRate;
    if (currentTime > DEMO_SESSION.duration_s) {
      currentTime = 0;
    }
    renderDashboard(currentTime);
  }
  requestAnimationFrame(tick);
}

btnPlayPause.addEventListener("click", () => {
  playing = !playing;
  btnPlayPause.textContent = playing ? "Pause" : "Play";
});

btnReset.addEventListener("click", () => {
  currentTime = 0;
  renderDashboard(currentTime);
});

scrubber.addEventListener("input", () => {
  currentTime = parseFloat(scrubber.value);
  renderDashboard(currentTime);
});

speedSelect.addEventListener("change", () => {
  playbackRate = parseFloat(speedSelect.value);
});

// --- EventFuser Interactive Playground ---
function renderFuserPlayground() {
  const minW = parseFloat(sliderMinWeight.value);
  const maxGap = parseFloat(sliderMaxGap.value);
  valMinWeight.textContent = `${minW.toFixed(1)} g`;
  valMaxGap.textContent = `${maxGap.toFixed(1)} s`;

  const fuser = new EventFuser({ minWeightDeltaG: minW, maxTimeGapS: maxGap });
  let confirmedCount = 0;
  let rejectedCount = 0;

  fuserScenariosEl.innerHTML = FUSER_SCENARIOS.map((sc) => {
    const { event, reason } = fuser.evaluate(sc.tracked, sc.reading);
    if (event) confirmedCount += 1;
    else rejectedCount += 1;

    const pill = event
      ? `<span class="badge badge-ok">CONFIRMED</span>`
      : `<span class="badge badge-danger">REJECTED</span>`;

    return `
      <div class="scenario-item">
        <div>
          <strong>${sc.title}</strong>
          <div class="scenario-meta">
            track=#${sc.tracked.track_id} (${sc.tracked.label} @ ${sc.tracked.timestamp_s.toFixed(1)}s)
            · sensor=+${sc.reading.weight_delta_g.toFixed(1)}g @ ${sc.reading.timestamp_s.toFixed(1)}s
            · ${reason}
          </div>
        </div>
        ${pill}
      </div>
    `;
  }).join("");

  fuserSummary.innerHTML = `
    <strong>Result across ${FUSER_SCENARIOS.length} events:</strong>
    ${confirmedCount} confirmed, ${rejectedCount} rejected
    (using <code>min_weight_delta_g=${minW.toFixed(1)}</code>, <code>max_time_gap_s=${maxGap.toFixed(1)}</code>).
  `;
}

sliderMinWeight.addEventListener("input", renderFuserPlayground);
sliderMaxGap.addEventListener("input", renderFuserPlayground);

// --- Local Image Preview in ONNX Slot ---
btnUpload.addEventListener("click", () => imageUpload.click());
imageUpload.addEventListener("change", () => {
  const file = imageUpload.files && imageUpload.files[0];
  if (!file) return;
  const reader = new FileReader();
  reader.onload = () => {
    uploadedPreview.src = String(reader.result);
    uploadedPreview.hidden = false;
    onnxStatus.textContent = `Loaded "${file.name}" — export trained EMOv2-5M to web/models/emov2_5m.onnx to run live in-browser masks.`;
  };
  reader.readAsDataURL(file);
});

// Boot
initArchitectureDiagram();
renderFuserPlayground();
renderDashboard(0);
requestAnimationFrame(tick);
