/* global Chart */

const $ = (id) => document.getElementById(id);
const miniLogEl = $("miniLog");
const phaseEl = $("phaseEl");
const productEl = $("product");
const primaryEmoEl = $("primaryEmo");
const confidenceEl = $("confidence");
const transcriptLiveEl = $("transcriptLive");
const emotionTimelineTrack = $("emotionTimelineTrack");
const segmentTableBody = $("segmentTableBody");
const statSegments = $("statSegments");
const statDuration = $("statDuration");
const statEmotions = $("statEmotions");
const statProcess = $("statProcess");
const timelineMid = $("timelineMid");
const timelineEnd = $("timelineEnd");
const timelineWaitingEl = $("timelineWaiting");
const emotionLegendEl = $("emotionLegend");

let sessionDurationSec = null;
let lastHopTEndSec = 0;
let chartRafId = null;
let lastChartXMax = 0;

let timelineSegments = [];
/** MERaLiON hop마다 { tEnd, label, prob, bg, fg, emoji } — 타임라인·표는 이걸로 비겹침 구간을 재계산 */
let rawHopEvents = [];
let processTimerId = null;
let processT0 = 0;
/** true: 타임라인·표·차트 X축을 재생 위치(currentTime)까지만 공개(서버가 앞서도 화면은 스트림처럼). */
let followPlayback = false;

const CHART_MAX_POINTS = 12000;
const X_EXTENT_PAD_SEC = 0.08;
const X_MAX_EPS = 0.015;

const EMOTION_PALETTE = {
  happy: { bg: "#22c55e", fg: "#ffffff", emoji: "😊" },
  neutral: { bg: "#9ca3af", fg: "#111827", emoji: "😐" },
  surprised: { bg: "#fb923c", fg: "#111827", emoji: "😮" },
  angry: { bg: "#ef4444", fg: "#ffffff", emoji: "😠" },
  sad: { bg: "#3b82f6", fg: "#ffffff", emoji: "😢" },
  fearful: { bg: "#a855f7", fg: "#ffffff", emoji: "😨" },
  disgusted: { bg: "#65a30d", fg: "#ffffff", emoji: "🤢" },
};

function normEmotion(s) {
  return String(s || "neutral")
    .trim()
    .toLowerCase();
}

function emotionStyleFor(label) {
  const n = normEmotion(label);
  if (n.includes("happy")) return { ...EMOTION_PALETTE.happy, key: "happy" };
  if (n.includes("angry")) return { ...EMOTION_PALETTE.angry, key: "angry" };
  if (n.includes("surpris")) return { ...EMOTION_PALETTE.surprised, key: "surprised" };
  if (n.includes("neutral")) return { ...EMOTION_PALETTE.neutral, key: "neutral" };
  if (n.includes("sad")) return { ...EMOTION_PALETTE.sad, key: "sad" };
  if (n.includes("fear")) return { ...EMOTION_PALETTE.fearful, key: "fearful" };
  if (n.includes("disgust")) return { ...EMOTION_PALETTE.disgusted, key: "disgusted" };
  return { ...EMOTION_PALETTE.neutral, key: "other", emoji: "❔" };
}

function primaryClassProb(msg) {
  const p = msg.emotion_probs;
  if (Array.isArray(p) && p.length) return Number(p[0].prob);
  return msg.confidence != null ? Number(msg.confidence) : 0;
}

/** hop 종료 시각 순으로 [t_prev, t_end] 구간에 그 hop의 감정을 부여 (미분석 꼬리는 채우지 않음) */
function buildDisplaySegmentsFromHops(hops, _durationSec) {
  if (!hops.length) return [];
  const sorted = [...hops].sort((a, b) => a.tEnd - b.tEnd);
  const out = [];
  let tPrev = 0;
  for (let i = 0; i < sorted.length; i++) {
    const h = sorted[i];
    const t1 = h.tEnd;
    if (t1 > tPrev + 1e-9) {
      out.push({
        t0: tPrev,
        t1,
        label: h.label,
        prob: h.prob,
        bg: h.bg,
        fg: h.fg,
        emoji: h.emoji,
      });
    }
    tPrev = t1;
  }
  return out;
}

function rebuildTimelineAndTableFromRawHops() {
  timelineSegments = buildDisplaySegmentsFromHops(rawHopEvents, sessionDurationSec);
  if (segmentTableBody) {
    segmentTableBody.innerHTML = "";
    timelineSegments.forEach((seg, i) => {
      const st = { bg: seg.bg, fg: seg.fg, emoji: seg.emoji };
      appendSegmentRow(i + 1, seg.t0, seg.t1, seg.label, seg.prob, st);
    });
  }
  renderTimeline();
  updateSummaryStats();
}

function appendMiniLog(text, isError) {
  if (!miniLogEl) return;
  const div = document.createElement("div");
  div.className = isError ? "err" : "";
  div.textContent = text;
  miniLogEl.appendChild(div);
  miniLogEl.scrollTop = miniLogEl.scrollHeight;
}

function setTranscriptLive(text) {
  if (!transcriptLiveEl) return;
  const t = (text || "").trim();
  if (!t) {
    transcriptLiveEl.innerHTML = '<span class="placeholder">아직 전사 없음</span>';
    transcriptLiveEl.classList.remove("is-active");
    return;
  }
  transcriptLiveEl.textContent = t;
  transcriptLiveEl.classList.add("is-active");
}

function setTranscriptPlaceholder(html) {
  if (!transcriptLiveEl) return;
  transcriptLiveEl.innerHTML = html;
  transcriptLiveEl.classList.remove("is-active");
}

function timelineTotalSec() {
  const d = sessionDurationSec;
  if (d != null && d > 0) return d;
  return Math.max(lastHopTEndSec, 0.5);
}

function setTimelineWaiting(show) {
  if (!timelineWaitingEl) return;
  timelineWaitingEl.hidden = !show;
}

function buildEmotionLegend() {
  if (!emotionLegendEl) return;
  const rows = [
    ["Happy", EMOTION_PALETTE.happy.bg],
    ["Neutral", EMOTION_PALETTE.neutral.bg],
    ["Surprised", EMOTION_PALETTE.surprised.bg],
    ["Angry", EMOTION_PALETTE.angry.bg],
    ["Sad", EMOTION_PALETTE.sad.bg],
    ["Fearful", EMOTION_PALETTE.fearful.bg],
    ["Disgusted", EMOTION_PALETTE.disgusted.bg],
  ];
  emotionLegendEl.innerHTML = rows
    .map(
      ([name, c]) =>
        `<span class="leg-item"><span class="swatch" style="background:${c}" aria-hidden="true"></span>${escapeHtml(name)}</span>`,
    )
    .join("");
}

function playbackCutoffSec() {
  if (!followPlayback || !player || !Number.isFinite(player.currentTime)) return Infinity;
  return player.currentTime;
}

function renderTimeline() {
  if (!emotionTimelineTrack) return;
  const total = timelineTotalSec();
  const tCut = playbackCutoffSec();
  emotionTimelineTrack.innerHTML = "";
  for (const seg of timelineSegments) {
    const t0v = seg.t0;
    const t1v = Math.min(seg.t1, tCut);
    if (t1v <= t0v) continue;
    const left = (t0v / total) * 100;
    const w = Math.max(0, ((t1v - t0v) / total) * 100);
    if (w <= 0) continue;
    const el = document.createElement("div");
    el.className = "timeline-seg";
    el.style.left = `${left}%`;
    el.style.width = `${w}%`;
    el.style.background = seg.bg;
    el.setAttribute("role", "img");
    el.title = `${seg.t0.toFixed(2)}–${seg.t1.toFixed(2)}s · ${seg.label} · ${(seg.prob * 100).toFixed(1)}%`;
    emotionTimelineTrack.appendChild(el);
  }
  if (timelineMid) timelineMid.textContent = `${(total / 2).toFixed(1)}s`;
  if (timelineEnd) timelineEnd.textContent = `${total.toFixed(1)}s`;
}

function updateSummaryStats() {
  const tCut = playbackCutoffSec();
  const visible = timelineSegments.filter((s) => s.t1 <= tCut + 0.02);
  const src = followPlayback ? visible : timelineSegments;
  if (statSegments) statSegments.textContent = String(src.length);
  if (statEmotions) {
    const uniq = new Set(src.map((s) => normEmotion(s.label)));
    statEmotions.textContent = String(uniq.size);
  }
}

function syncTableRowsToPlayback() {
  if (!segmentTableBody) return;
  if (!followPlayback) {
    segmentTableBody.querySelectorAll("tr").forEach((tr) => {
      tr.hidden = false;
    });
    return;
  }
  const tCut = Number.isFinite(player?.currentTime) ? player.currentTime : 0;
  segmentTableBody.querySelectorAll("tr").forEach((tr) => {
    const te = parseFloat(tr.dataset.tEnd, 10);
    tr.hidden = Number.isFinite(te) && te > tCut + 0.08;
  });
}

function formatSegmentRange(t0, t1) {
  const d = t1 - t0;
  const dec = d < 0.2 ? 2 : 1;
  return `${t0.toFixed(dec)}–${t1.toFixed(dec)}`;
}

function appendSegmentRow(idx, t0, t1, label, prob, style) {
  if (!segmentTableBody) return;
  const dur = t1 - t0;
  const pct = Math.min(100, Math.max(0, prob * 100));
  const tr = document.createElement("tr");
  tr.dataset.tEnd = String(t1);
  tr.innerHTML = `
    <td>${idx}</td>
    <td>${formatSegmentRange(t0, t1)}</td>
    <td>${dur.toFixed(1)}s</td>
    <td><span class="emo-badge" style="background:${style.bg};color:${style.fg}">${style.emoji} ${escapeHtml(label)}</span></td>
    <td class="conf-cell">
      <div class="conf-bar-wrap"><div class="conf-bar-fill" style="width:${pct.toFixed(1)}%;background:${style.bg}"></div></div>
      ${pct.toFixed(1)}%
    </td>
  `;
  segmentTableBody.appendChild(tr);
}

function escapeHtml(s) {
  const d = document.createElement("div");
  d.textContent = s;
  return d.innerHTML;
}

function resetDashboardState() {
  timelineSegments = [];
  rawHopEvents = [];
  lastHopTEndSec = 0;
  if (segmentTableBody) segmentTableBody.innerHTML = "";
  if (emotionTimelineTrack) emotionTimelineTrack.innerHTML = "";
  if (statSegments) statSegments.textContent = "0";
  if (statEmotions) statEmotions.textContent = "0";
  if (statProcess) statProcess.textContent = "—";
  if (miniLogEl) miniLogEl.innerHTML = "";
  if (timelineMid) timelineMid.textContent = "—";
  if (timelineEnd) timelineEnd.textContent = "—";
  setTimelineWaiting(false);
  followPlayback = false;
}

function startProcessTimer() {
  if (processTimerId) clearInterval(processTimerId);
  processT0 = performance.now();
  processTimerId = setInterval(() => {
    if (!statProcess) return;
    const sec = (performance.now() - processT0) / 1000;
    statProcess.textContent = `${sec.toFixed(2)}s (진행)`;
  }, 150);
}

function stopProcessTimer(finalSec) {
  if (processTimerId) {
    clearInterval(processTimerId);
    processTimerId = null;
  }
  if (statProcess != null && finalSec != null) statProcess.textContent = `${finalSec.toFixed(2)}s`;
}

const fileInput = $("file");
const uploadBtn = $("uploadBtn");
const goBtn = $("goBtn");
const player = $("player");
const sessionPill = $("sessionPill");

let sessionId = null;
let objectUrl = null;
let chartM;
let chartS;

const axisStyle = {
  ticks: { color: "#8b949e" },
  grid: { color: "#30363d" },
};

/** MERaLiON·MSP 차트 범례·곡선 색 공통 (Valence / Arousal / Dominance) */
const VAD_CHART_COLORS = {
  v: "#16a34a",
  a: "#db2777",
  d: "#2563eb",
};

function wsUrl(sid) {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  return `${proto}://${location.host}/ws/stream/${sid}`;
}

function stopChartTimeAxisLoop() {
  if (chartRafId != null) {
    cancelAnimationFrame(chartRafId);
    chartRafId = null;
  }
}

function tickChartTimeAxis() {
  chartRafId = requestAnimationFrame(tickChartTimeAxis);
  const dur = sessionDurationSec;
  const tPlay = player && Number.isFinite(player.currentTime) ? player.currentTime : 0;
  const extent = followPlayback ? tPlay : Math.max(lastHopTEndSec, tPlay);
  const cap = dur != null && dur > 0 ? dur : Math.max(lastHopTEndSec, tPlay) + 5;
  const xmax = Math.min(cap, Math.max(extent + X_EXTENT_PAD_SEC, 0.35));
  if (Math.abs(xmax - lastChartXMax) >= X_MAX_EPS) {
    lastChartXMax = xmax;
    [chartM, chartS].forEach((c) => {
      if (!c) return;
      c.options.scales.x.max = xmax;
      c.options.scales.x.min = 0;
      c.update("none");
    });
  }
  renderTimeline();
  syncTableRowsToPlayback();
  updateSummaryStats();
}

function startChartTimeAxisLoop() {
  stopChartTimeAxisLoop();
  lastChartXMax = 0;
  tickChartTimeAxis();
}

function makeChart(canvasId, yMin, yMax) {
  const ctx = $(canvasId).getContext("2d");
  const col = VAD_CHART_COLORS;
  return new Chart(ctx, {
    type: "line",
    data: {
      datasets: [
        {
          label: "Valence",
          data: [],
          borderColor: col.v,
          tension: 0,
          pointRadius: 0,
          borderWidth: 2,
          spanGaps: false,
        },
        {
          label: "Arousal",
          data: [],
          borderColor: col.a,
          tension: 0,
          pointRadius: 0,
          borderWidth: 2,
          spanGaps: false,
        },
        {
          label: "Dominance",
          data: [],
          borderColor: col.d,
          tension: 0,
          pointRadius: 0,
          borderWidth: 2,
          spanGaps: false,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      animation: false,
      transitions: { active: { animation: { duration: 0 } } },
      interaction: { mode: "index", intersect: false },
      plugins: { legend: { labels: { color: "#c9d1d9", boxWidth: 10, font: { size: 10 } } } },
      scales: {
        y: { min: yMin, max: yMax, ...axisStyle },
        x: {
          type: "linear",
          min: 0,
          max: 1,
          ticks: { color: "#8b949e", maxRotation: 0 },
          title: { display: true, text: "시간 (s)", color: "#8b949e", font: { size: 11 } },
          ...axisStyle,
        },
      },
    },
  });
}

function initCharts() {
  chartM = makeChart("chartM", 0, 1);
  chartS = makeChart("chartS", 0, 1);
}

function trimChartPoints(chart) {
  if (!chart) return;
  while (chart.data.datasets[0].data.length > CHART_MAX_POINTS) {
    chart.data.datasets.forEach((ds) => ds.data.shift());
  }
}

function pushChartXY(chart, tSec, v, a, d) {
  if (!chart || v == null || a == null || d == null) return;
  const x = Number(tSec);
  chart.data.datasets[0].data.push({ x, y: v });
  chart.data.datasets[1].data.push({ x, y: a });
  chart.data.datasets[2].data.push({ x, y: d });
  trimChartPoints(chart);
  chart.update("none");
}

function pushChartGap(chart, tSec) {
  if (!chart) return;
  const x = Number(tSec);
  chart.data.datasets.forEach((ds) => ds.data.push({ x, y: null }));
  trimChartPoints(chart);
  chart.update("none");
}

fileInput.addEventListener("change", () => {
  uploadBtn.disabled = !fileInput.files?.length;
});

uploadBtn.addEventListener("click", async () => {
  const f = fileInput.files?.[0];
  if (!f) return;
  uploadBtn.disabled = true;
  goBtn.disabled = true;
  sessionId = null;
  if (objectUrl) URL.revokeObjectURL(objectUrl);
  objectUrl = URL.createObjectURL(f);
  player.src = objectUrl;

  const fd = new FormData();
  fd.append("file", f, f.name);
  try {
    const res = await fetch("/api/sessions", { method: "POST", body: fd });
    if (!res.ok) throw new Error(await res.text());
    const data = await res.json();
    sessionId = data.session_id;
    sessionDurationSec = Number(data.duration_sec);
    sessionPill.hidden = false;
    sessionPill.textContent = `${data.session_id.slice(0, 8)}… · ${data.duration_sec.toFixed(2)}s`;
    goBtn.disabled = false;
    if (statDuration) statDuration.textContent = `${Number(data.duration_sec).toFixed(1)}s`;
    appendMiniLog(`업로드 OK · ${data.num_samples} samples @ ${data.sample_rate} Hz`);
  } catch (e) {
    appendMiniLog("업로드 실패: " + e, true);
    sessionPill.hidden = true;
    sessionDurationSec = null;
    if (statDuration) statDuration.textContent = "—";
  } finally {
    uploadBtn.disabled = !fileInput.files?.length;
  }
});

function resetCharts() {
  stopChartTimeAxisLoop();
  lastHopTEndSec = 0;
  lastChartXMax = 0;
  [chartM, chartS].forEach((c) => {
    if (!c) return;
    c.data.datasets.forEach((ds) => {
      ds.data = [];
    });
    c.options.scales.x.min = 0;
    c.options.scales.x.max = 1;
    c.update("none");
  });
}

goBtn.addEventListener("click", async () => {
  if (!sessionId) return;
  resetDashboardState();
  primaryEmoEl.textContent = "—";
  confidenceEl.textContent = "—";
  if (phaseEl) phaseEl.textContent = "스트리밍";
  productEl.textContent = "—";
  setTranscriptLive("");
  resetCharts();

  let windowSec = parseFloat($("serWindow")?.value ?? "4");
  let hopSec = parseFloat($("serHop")?.value ?? "1");
  if (!Number.isFinite(windowSec)) windowSec = 4;
  if (!Number.isFinite(hopSec)) hopSec = 1;
  if (hopSec > windowSec) hopSec = windowSec;

  const sttEl = $("sttEnabled");
  const enableStt = Boolean(sttEl && sttEl.checked);

  const ws = new WebSocket(wsUrl(sessionId));
  ws.onopen = () => {
    followPlayback = true;
    const mspEl = $("mspDimEnabled");
    const enableMspDim = Boolean(mspEl && mspEl.checked && !mspEl.disabled);
    ws.send(
      JSON.stringify({
        type: "start",
        window_sec: windowSec,
        hop_sec: hopSec,
        enable_msp_dim: enableMspDim,
        enable_stt: enableStt,
      }),
    );
    player.currentTime = 0;
    player.play().catch((e) => appendMiniLog("audio play: " + e, true));
    if (enableStt) {
      setTranscriptPlaceholder('<span class="placeholder">전사 대기 중…</span>');
    } else {
      setTranscriptPlaceholder('<span class="placeholder">STT 비활성화</span>');
    }
    setTimelineWaiting(true);
    startChartTimeAxisLoop();
    startProcessTimer();
  };
  ws.onmessage = (ev) => {
    const msg = JSON.parse(ev.data);
    if (msg.type === "hop") {
      setTimelineWaiting(false);
      const tx = msg.t_end_sec != null ? Number(msg.t_end_sec) : 0;
      lastHopTEndSec = Math.max(lastHopTEndSec, tx);

      const label = msg.emotion_label_primary || "Neutral";
      const st = emotionStyleFor(label);
      const prob = primaryClassProb(msg);
      rawHopEvents.push({
        tEnd: tx,
        label,
        prob,
        bg: st.bg,
        fg: st.fg,
        emoji: st.emoji,
      });
      rebuildTimelineAndTableFromRawHops();

      pushChartXY(chartM, tx, msg.valence, msg.arousal, msg.dominance);
      if (msg.msp_valence != null) {
        pushChartXY(chartS, tx, msg.msp_valence, msg.msp_arousal, msg.msp_dominance);
      } else {
        pushChartGap(chartS, tx);
      }

      productEl.textContent = msg.product_label ?? "—";
      primaryEmoEl.textContent = label;
      confidenceEl.textContent =
        msg.confidence != null ? (Number(msg.confidence) * 100).toFixed(0) + "%" : "—";
    } else if (msg.type === "transcript") {
      setTranscriptLive(msg.text || "");
    } else if (msg.type === "transcript_error") {
      appendMiniLog("STT: " + (msg.message || "오류"), true);
    } else if (msg.type === "started") {
      const w = msg.window_sec != null ? Number(msg.window_sec).toFixed(2) : "?";
      const h = msg.hop_sec != null ? Number(msg.hop_sec).toFixed(2) : "?";
      let mspPart = "";
      if (msg.msp_dim_loaded === false) mspPart = " · MSP-DIM(미탑재)";
      else mspPart = msg.enable_msp_dim ? " · MSP-DIM(켜짐)" : " · MSP-DIM(꺼짐)";
      const sttPart =
        msg.enable_stt === false
          ? " · STT(꺼짐)"
          : msg.stt_mode === "wlk"
            ? " · STT(WLK)"
            : " · STT(엔진 없음)";
      appendMiniLog(`시작 · SER ${w}s / hop ${h}s${sttPart}${mspPart}`);
    } else if (msg.type === "done") {
      const elapsed = (performance.now() - processT0) / 1000;
      stopProcessTimer(elapsed);
      if (phaseEl) phaseEl.textContent = "완료";
      setTimelineWaiting(false);
      followPlayback = false;
      stopChartTimeAxisLoop();
      rebuildTimelineAndTableFromRawHops();
      const end =
        sessionDurationSec != null && sessionDurationSec > 0
          ? sessionDurationSec
          : Math.max(lastHopTEndSec, player.currentTime || 0);
      [chartM, chartS].forEach((c) => {
        if (!c) return;
        c.options.scales.x.max = end;
        c.options.scales.x.min = 0;
        c.update("none");
      });
      syncTableRowsToPlayback();
      renderTimeline();
      updateSummaryStats();
      appendMiniLog("처리 완료");
      ws.close();
    } else if (msg.type === "error") {
      stopProcessTimer(null);
      if (statProcess) statProcess.textContent = "오류";
      appendMiniLog("오류: " + msg.message, true);
      if (phaseEl) phaseEl.textContent = "오류";
      setTimelineWaiting(false);
      followPlayback = false;
      stopChartTimeAxisLoop();
      syncTableRowsToPlayback();
      renderTimeline();
      updateSummaryStats();
      ws.close();
    }
  };
  ws.onerror = () => {
    appendMiniLog("WebSocket 오류", true);
    stopProcessTimer(null);
    setTimelineWaiting(false);
    followPlayback = false;
    stopChartTimeAxisLoop();
    syncTableRowsToPlayback();
    renderTimeline();
    updateSummaryStats();
  };
});

buildEmotionLegend();

async function syncMspToggleFromHealth() {
  const el = $("mspDimEnabled");
  if (!el) return;
  try {
    const r = await fetch("/health");
    if (!r.ok) return;
    const h = await r.json();
    if (!h.msp_baseline_loaded) {
      el.checked = false;
      el.disabled = true;
      el.title =
        "서버에 MSP-DIM이 로드되지 않았습니다. SER_ENABLE_MSP_BASELINE 등 설정·의존성을 확인하세요.";
    } else {
      el.disabled = false;
      el.title = "이 실행에서 audEERING MSP-DIM 보조 곡선·hop 필드를 켜거나 끕니다.";
      el.checked = Boolean(h.msp_baseline_enabled);
    }
  } catch {
    el.title = "헬스 확인 실패 — 기본값으로 체크 상태를 유지합니다.";
  }
}

try {
  if (typeof Chart === "undefined") {
    appendMiniLog("Chart.js 로드 실패 · 곡선 비활성", true);
  } else {
    initCharts();
  }
} catch (e) {
  appendMiniLog("차트 초기화 실패: " + e, true);
  chartM = null;
  chartS = null;
}

syncMspToggleFromHealth();
