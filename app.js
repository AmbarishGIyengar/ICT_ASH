/**
 * ICT Engine Dashboard — app.js
 *
 * Polls three endpoints every POLL_INTERVAL_S seconds:
 *   GET /data-source  → data source badge (LIVE / MOCK / fallback)
 *   GET /analyze      → latest StackOutput (confidence, alignment, layers)
 *   GET /health       → runner metrics (cycles, errors, latency, uptime)
 *
 * The DATA SOURCE BADGE is the primary visual indicator of whether
 * live Angel One data or synthetic mock data is currently being used.
 *   🟢 LIVE · Angel One SmartAPI  — real market OHLCV
 *   🟡 MOCK · <scenario>          — deterministic synthetic data
 *   🔴 MOCK FALLBACK · <scenario> — live was requested but failed
 */

const API = "http://127.0.0.1:8000";
const POLL_INTERVAL_S = 5;

// ── State ─────────────────────────────────────────────────
let countdown = POLL_INTERVAL_S;
let cdTimer   = null;

// ── Helpers ───────────────────────────────────────────────

function $(id) { return document.getElementById(id); }

function setText(id, text) {
  const el = $(id);
  if (el) el.textContent = text;
}

function formatUptime(seconds) {
  seconds = Math.round(seconds);
  if (seconds < 60)   return `${seconds}s`;
  if (seconds < 3600) return `${Math.floor(seconds / 60)}m ${seconds % 60}s`;
  return `${Math.floor(seconds / 3600)}h ${Math.floor((seconds % 3600) / 60)}m`;
}

function formatTime(isoStr) {
  if (!isoStr) return "—";
  try { return new Date(isoStr).toLocaleTimeString(); }
  catch { return isoStr; }
}

/** Map alignment string → CSS class */
function alignClass(a) {
  if (!a) return "align-neutral";
  if (a.includes("FULL_BULLISH")) return "align-full-bull";
  if (a.includes("FULL_BEARISH")) return "align-full-bear";
  if (a.includes("PARTIAL"))      return "align-partial";
  if (a.includes("COUNTER"))      return "align-counter";
  if (a.includes("CONFLICT"))     return "align-conflict";
  return "align-neutral";
}

/** Shorten long state names */
function shortState(s) {
  return ({
    TREND_CONTINUATION: "Trending",
    REPRICING:          "Repricing",
    INTERNAL_SHIFT:     "Int. Shift",
    REVERSAL_PENDING:   "Rev. Pending",
    CONFIRMED_REVERSAL: "Confirmed Rev.",
    RANGE:              "Range",
  })[s] || s || "—";
}

// ── Data Source Badge ─────────────────────────────────────

function updateDataSourceBadge(ds) {
  const badge = $("ds-badge");
  const label = $("ds-label");
  if (!badge || !label) return;
  badge.setAttribute("data-mode", ds.data_mode || "error");
  label.textContent = ds.label || "Unknown";
}

// ── Stack Overview ────────────────────────────────────────

function updateStack(data) {
  const conf      = data.stack_confidence ?? 0;
  const alignment = data.alignment_classification ?? "—";
  const bias      = data.dominant_bias ?? "—";
  const conflict  = data.conflict_flag;

  // Confidence number + bar
  setText("stack-confidence", conf.toFixed(1));
  const fill = $("confidence-fill");
  if (fill) {
    fill.style.width = `${Math.min(conf, 100)}%`;
    fill.className   = "confidence-fill " +
      (conf >= 60 ? "conf-high" : conf >= 35 ? "conf-medium" : "conf-low");
  }

  // Alignment
  const alignEl = $("stack-alignment");
  if (alignEl) {
    alignEl.textContent = alignment.replace(/_/g, " ");
    alignEl.className   = "metric-value small " + alignClass(alignment);
  }

  // Dominant bias
  const biasEl = $("dominant-bias");
  if (biasEl) {
    biasEl.textContent = bias;
    biasEl.setAttribute("data-bias", bias);
  }

  // Conflict
  const cfEl = $("conflict-flag");
  if (cfEl) {
    cfEl.textContent = conflict ? "YES" : "NO";
    cfEl.style.color = conflict ? "var(--danger)" : "var(--bull)";
  }
}

// ── Layer Cards ───────────────────────────────────────────

function updateLayer(name, layer) {
  if (!layer) return;
  const { bias, state, health, confidence, repricing } = layer;

  const hBadge = $(`health-${name}`);
  if (hBadge) {
    hBadge.textContent = health ?? "—";
    hBadge.setAttribute("data-health", health ?? "");
  }

  const biasEl = $(`bias-${name}`);
  if (biasEl) {
    biasEl.textContent = bias ?? "—";
    biasEl.setAttribute("data-bias", bias ?? "");
  }

  setText(`state-${name}`,   shortState(state));
  setText(`conf-${name}`,    confidence != null ? confidence.toFixed(1) : "—");
  setText(`reprice-${name}`, repricing ? "Yes" : "No");
}

// ── Metrics Bar ───────────────────────────────────────────

function updateMetrics(health, engineLatencyMs) {
  setText("m-cycles",         health.cycle_count    ?? 0);
  setText("m-errors",         health.error_count    ?? 0);
  setText("m-latency",        health.last_cycle_ms  != null ? `${health.last_cycle_ms.toFixed(0)} ms` : "—");
  setText("m-uptime",         health.uptime_s       != null ? formatUptime(health.uptime_s) : "—");
  setText("m-live-fails",     health.live_failures  ?? 0);
  setText("m-engine-latency", engineLatencyMs       != null ? `${engineLatencyMs.toFixed(1)} ms` : "—");
}

// ── Error Banner ──────────────────────────────────────────

function showError(msg) {
  const b = $("error-banner"), t = $("error-text");
  if (b) b.classList.remove("hidden");
  if (t) t.textContent = msg;
}

function hideError() {
  const b = $("error-banner");
  if (b) b.classList.add("hidden");
}

// ── Countdown Timer ───────────────────────────────────────

function startCountdown() {
  clearInterval(cdTimer);
  countdown = POLL_INTERVAL_S;
  cdTimer   = setInterval(() => {
    countdown = Math.max(0, countdown - 1);
    setText("hdr-countdown",
      countdown > 0 ? `Refresh in ${countdown}s` : "Refreshing…");
  }, 1000);
}

// ── Main Poll ─────────────────────────────────────────────

async function poll() {
  try {
    const [dsRes, analyzeRes, healthRes] = await Promise.all([
      fetch(`${API}/data-source`),
      fetch(`${API}/analyze`),
      fetch(`${API}/health`),
    ]);

    // Data source badge — update even if analyze/health fail
    if (dsRes.ok) {
      const ds = await dsRes.json();
      updateDataSourceBadge(ds);
    }

    if (!analyzeRes.ok || !healthRes.ok) {
      throw new Error(
        `API error — analyze: ${analyzeRes.status}, health: ${healthRes.status}`
      );
    }

    const data   = await analyzeRes.json();
    const health = await healthRes.json();

    // Header bar
    setText("hdr-symbol",  health.symbol ?? "—");
    setText("hdr-cycle",   `Cycle ${health.cycle_count ?? 0}`);
    setText("hdr-updated", `Updated ${formatTime(data._computed_at_iso)}`);

    // Stack metrics
    updateStack(data);

    // Layer cards
    const ls = data.layer_summary || {};
    updateLayer("SWING",    ls.SWING);
    updateLayer("INTRADAY", ls.INTRADAY);
    updateLayer("SCALP",    ls.SCALP);

    // Metrics bar
    updateMetrics(health, data.total_latency_ms);

    hideError();

  } catch (err) {
    console.error("Poll error:", err);
    showError(`Connection error — retrying in ${POLL_INTERVAL_S}s`);

    const badge = $("ds-badge"), label = $("ds-label");
    if (badge) badge.setAttribute("data-mode", "error");
    if (label) label.textContent = "ERROR · Cannot reach server";
  }

  startCountdown();
}

// ── Bootstrap ─────────────────────────────────────────────

poll();
setInterval(poll, POLL_INTERVAL_S * 1000);
