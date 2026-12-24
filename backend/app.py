"""
app.py
─────────────────────────────────────────────────────────────────────────────
Unified ICT Multi-Layer Engine — FastAPI Application

Single entry point for the entire backend.  Starts a LiveRunner on startup
that continuously drives the MultiLayerOrchestrator with synthetic OHLCV
candles and stores results in a thread-safe rolling buffer.

Configuration (environment variables, all optional):
  ICT_SYMBOL        — Trading symbol label            (default: NIFTY)
  ICT_SCENARIO      — Mock data scenario              (default: trending_bullish)
  ICT_SEED          — Random seed for mock data       (default: 42)
  ICT_INTERVAL_S    — Poll interval in seconds        (default: 5)
  ICT_AI_ENABLED    — Enable AI interpretation        (default: false)
  ICT_AI_API_KEY    — Anthropic API key for AI layer  (default: "")
  ICT_STORE_MAXLEN  — Rolling buffer size             (default: 200)

Endpoints:
  GET /              — Service status
  GET /health        — Runner metrics + store info
  GET /config        — Engine configuration snapshot
  GET /scenarios     — Available mock scenarios
  GET /analyze       — Latest StackOutput (or 404 if no cycle yet)
  GET /analyze/history?n=50  — Last N results (oldest-to-newest)
  GET /analyze/layers        — Per-layer engine states from latest stack

Run:
  uvicorn app:app --host 0.0.0.0 --port 8000 --reload
"""
from __future__ import annotations

import logging
import os
import sys
from contextlib import asynccontextmanager
from typing import Any, Dict, Optional

import asyncio

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

# ── Ensure src/backend is on the Python path ─────────────────────────────────
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from runner import LiveRunner
from adapters.mock_adapter import SCENARIOS
from adapters.angel_one_adapter import check_credentials

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
)
logger = logging.getLogger("ict.app")

# ── Configuration from environment ────────────────────────────────────────────
_SYMBOL      = os.environ.get("ICT_SYMBOL",    "NIFTY")
_SCENARIO    = os.environ.get("ICT_SCENARIO",  "trending_bullish")
_SEED        = int(os.environ.get("ICT_SEED",        "42"))
_INTERVAL_S  = float(os.environ.get("ICT_INTERVAL_S", "5"))
_AI_ENABLED  = os.environ.get("ICT_AI_ENABLED", "false").lower() in ("1", "true", "yes")
_AI_API_KEY  = os.environ.get("ICT_AI_API_KEY", "")
_STORE_MAXLEN = int(os.environ.get("ICT_STORE_MAXLEN", "200"))

# ── Live mode — Angel One SmartAPI ────────────────────────────────────────────
_LIVE_MODE = os.environ.get("ICT_LIVE_MODE", "false").lower() in ("1", "true", "yes")

# Default credentials path: angel_one_credentials.txt at project root (2 levels up)
_DEFAULT_CREDS = os.path.normpath(
    os.path.join(_THIS_DIR, "..", "..", "angel_one_credentials.txt")
)
_CREDENTIALS_PATH = os.environ.get("ICT_CREDENTIALS_PATH", _DEFAULT_CREDS)

# ── Application state ─────────────────────────────────────────────────────────
_runner: Optional[LiveRunner] = None


# ── Lifespan (startup / shutdown) ─────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    global _runner

    # Resolve effective data mode
    effective_live = _LIVE_MODE
    creds_status   = "N/A"
    if _LIVE_MODE:
        ready, creds_status = check_credentials(_CREDENTIALS_PATH)
        if not ready:
            effective_live = False
            logger.warning(f"Live mode requested but credentials not ready: {creds_status}")

    logger.info(
        f"Starting ICT engine | symbol={_SYMBOL} | "
        f"mode={'LIVE' if effective_live else 'MOCK'} | "
        f"scenario={_SCENARIO} | interval={_INTERVAL_S}s | "
        f"ai={'on' if _AI_ENABLED else 'off'}"
    )

    _runner = LiveRunner(
        symbol=_SYMBOL,
        scenario=_SCENARIO,
        seed=_SEED,
        interval_s=_INTERVAL_S,
        store_maxlen=_STORE_MAXLEN,
        include_ai=_AI_ENABLED,
        ai_api_key=_AI_API_KEY if _AI_ENABLED else None,
        live_mode=effective_live,
        credentials_path=_CREDENTIALS_PATH if effective_live else None,
    )
    await _runner.start()

    # Run first cycle immediately so the first /analyze request never returns 404
    await _runner._run_cycle()

    yield  # Application running

    logger.info("Shutting down ICT engine…")
    if _runner:
        await _runner.stop()


# ── FastAPI app ────────────────────────────────────────────────────────────────

app = FastAPI(
    title="ICT Multi-Layer Engine",
    description=(
        "Deterministic institutional market analysis engine. "
        "Multi-timeframe ICT methodology — SWING / INTRADAY / SCALP."
    ),
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    # The dashboard at /ui is same-origin. Other sites must not be able to call
    # this API, because POST /credentials accepts broker login details.
    allow_origins=[o for o in os.environ.get("ICT_CORS_ORIGINS", "http://localhost:8080,http://127.0.0.1:8080").split(",") if o],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Serve frontend dashboard at /ui ───────────────────────────────────────────
_FRONTEND_DIR = os.path.normpath(os.path.join(_THIS_DIR, "..", "frontend"))
if os.path.isdir(_FRONTEND_DIR):
    app.mount("/ui", StaticFiles(directory=_FRONTEND_DIR, html=True), name="frontend")
    logger.info(f"Frontend served at /ui  (from {_FRONTEND_DIR})")
else:
    logger.warning(f"Frontend directory not found: {_FRONTEND_DIR}")


# ─────────────────────────────────────────────────────────────────────────────
# ENDPOINTS
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/dashboard", include_in_schema=False)
def dashboard():
    """Redirect to the frontend dashboard."""
    return RedirectResponse(url="/ui/index.html")


@app.get("/data-source", summary="Current data source status")
def data_source() -> Dict[str, Any]:
    """
    Returns exactly what data source the engine is currently using.
    Used by the dashboard to display the data source badge.
    """
    if _runner is None:
        return {"data_mode": "unknown", "label": "Not started", "status": "error"}

    latest = _runner.store.get_latest()
    raw_source = latest.get("_data_source", "mock") if latest else "mock"

    if _runner.live_mode and raw_source == "live":
        return {
            "data_mode":  "live",
            "label":      "LIVE · Angel One SmartAPI",
            "status":     "ok",
            "symbol":     _SYMBOL,
            "scenario":   None,
            "live_failures": _runner.metrics["live_failures"],
        }
    elif raw_source == "mock_fallback":
        return {
            "data_mode":  "mock_fallback",
            "label":      f"MOCK FALLBACK · {_SCENARIO}",
            "status":     "degraded",
            "symbol":     _SYMBOL,
            "scenario":   _SCENARIO,
            "live_failures": _runner.metrics["live_failures"],
        }
    else:
        return {
            "data_mode":  "mock",
            "label":      f"MOCK · {_SCENARIO}",
            "status":     "ok",
            "symbol":     _SYMBOL,
            "scenario":   _SCENARIO,
            "live_failures": 0,
        }


@app.get("/", summary="Service status")
def root() -> Dict[str, Any]:
    """Quick liveness probe."""
    return {
        "status": "running",
        "service": "ICT Multi-Layer Engine",
        "version": "2.0.0",
        "symbol": _SYMBOL,
        "scenario": _SCENARIO,
        "dashboard": "/dashboard",
    }


@app.get("/health", summary="Runner health metrics")
def health() -> Dict[str, Any]:
    """Return LiveRunner metrics + store status."""
    if _runner is None:
        raise HTTPException(status_code=503, detail="Runner not initialised")

    metrics = _runner.metrics
    metrics["store_empty"] = _runner.store.is_empty
    metrics["store_buffer_size"] = len(_runner.store.get_buffer(n=_STORE_MAXLEN))
    return metrics


@app.get("/config", summary="Engine configuration")
def config() -> Dict[str, Any]:
    """Return the active configuration used by this instance."""
    live_ready, creds_msg = check_credentials(_CREDENTIALS_PATH)
    return {
        "symbol": _SYMBOL,
        "scenario": _SCENARIO,
        "seed": _SEED,
        "interval_s": _INTERVAL_S,
        "ai_enabled": _AI_ENABLED,
        "store_maxlen": _STORE_MAXLEN,
        "data_mode": "live" if (_runner and _runner.live_mode) else "mock",
        "live_mode_requested": _LIVE_MODE,
        "credentials_path": _CREDENTIALS_PATH,
        "credentials_ready": live_ready,
        "credentials_status": creds_msg,
        "available_scenarios": list(SCENARIOS.keys()),
    }


@app.get("/scenarios", summary="Available mock scenarios")
def scenarios() -> Dict[str, Any]:
    """List all supported mock data scenarios with their parameters."""
    return {
        name: {
            "base_price": params["base"],
            "trend_per_bar": params["trend"],
            "volatility": params["vol"],
        }
        for name, params in SCENARIOS.items()
    }


@app.get("/analyze", summary="Latest engine output")
def analyze() -> Dict[str, Any]:
    """
    Return the most recent StackOutput produced by the engine.

    Raises 404 if no cycle has completed yet (start-up race — retry after 1s).
    """
    if _runner is None:
        raise HTTPException(status_code=503, detail="Runner not initialised")

    latest = _runner.store.get_latest()
    if latest is None:
        raise HTTPException(
            status_code=404,
            detail="No analysis cycle completed yet — retry in a moment",
        )
    return latest


@app.get("/analyze/history", summary="Rolling output history")
def analyze_history(
    n: int = Query(default=50, ge=1, le=500, description="Number of past results to return"),
) -> Dict[str, Any]:
    """
    Return the last N engine outputs (oldest-to-newest).

    Useful for charting confidence trends, bias history, or replay.
    """
    if _runner is None:
        raise HTTPException(status_code=503, detail="Runner not initialised")

    history = _runner.store.get_buffer(n=n)
    return {
        "count": len(history),
        "requested": n,
        "results": history,
    }


class CredentialsBody(BaseModel):
    api_key: str
    client_id: str
    mpin: str
    totp_secret: str


@app.post("/credentials", summary="Save Angel One credentials and switch to live mode")
async def set_credentials(body: CredentialsBody) -> Dict[str, Any]:
    """
    Write Angel One credentials to the credentials file and hot-restart the
    runner in live mode.  The dashboard calls this when the user submits the
    credentials panel.  Returns immediately with an error if any field is blank
    or the file cannot be written.
    """
    global _runner

    # Basic sanity check before touching the filesystem
    for field, val in body.model_dump().items():
        if not val.strip():
            raise HTTPException(
                status_code=400,
                detail=f"Field '{field}' must not be empty",
            )

    # Write credentials file
    creds_content = (
        f"ANGEL_API_KEY={body.api_key.strip()}\n"
        f"ANGEL_CLIENT_ID={body.client_id.strip()}\n"
        f"ANGEL_MPIN={body.mpin.strip()}\n"
        f"ANGEL_TOTP_SECRET={body.totp_secret.strip()}\n"
    )
    try:
        # Readable by this user only
        fd = os.open(_CREDENTIALS_PATH, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as fh:
            fh.write(creds_content)
    except OSError as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to write credentials file: {exc}",
        )

    # Validate the written file (checks all required keys are present / non-empty)
    ready, msg = check_credentials(_CREDENTIALS_PATH)
    if not ready:
        raise HTTPException(status_code=400, detail=f"Credentials invalid: {msg}")

    # Hot-restart the runner in live mode
    if _runner:
        await _runner.stop()

    _runner = LiveRunner(
        symbol=_SYMBOL,
        scenario=_SCENARIO,
        seed=_SEED,
        interval_s=_INTERVAL_S,
        store_maxlen=_STORE_MAXLEN,
        include_ai=_AI_ENABLED,
        ai_api_key=_AI_API_KEY if _AI_ENABLED else None,
        live_mode=True,
        credentials_path=_CREDENTIALS_PATH,
    )
    await _runner.start()
    # Run first cycle immediately so the next /analyze call reflects live data
    await _runner._run_cycle()

    return {
        "status": "ok",
        "message": "Credentials saved. Switched to live Angel One data.",
        "live_mode": _runner.live_mode,
    }


@app.get("/analyze/layers", summary="Per-layer engine states")
def analyze_layers() -> Dict[str, Any]:
    """
    Return per-layer engine state from the latest StackOutput.

    Extracts layer_summary and layer-level confidence/bias/state from the most
    recent stack dict without re-running the engine.
    """
    if _runner is None:
        raise HTTPException(status_code=503, detail="Runner not initialised")

    latest = _runner.store.get_latest()
    if latest is None:
        raise HTTPException(status_code=404, detail="No analysis cycle completed yet")

    layer_summary = latest.get("layer_summary", {})
    return {
        "symbol": _SYMBOL,
        "computed_at": latest.get("_computed_at_iso"),
        "stack_confidence": latest.get("stack_confidence"),
        "alignment_classification": latest.get("alignment_classification"),
        "dominant_bias": latest.get("dominant_bias"),
        "conflict_flag": latest.get("conflict_flag"),
        "layers": layer_summary,
    }
