"""
api/main.py
────────────
FastAPI backend for ICT Engine v2.

Endpoints:
  GET  /market_state          — Latest EngineOutput (with AI if enabled)
  GET  /market_state/history  — Rolling buffer (last N outputs)
  GET  /health                — Health check + metrics
  POST /interpret_screenshot  — Vision-based non-deterministic analysis
  GET  /config                — Current engine configuration (read-only)

Security guarantees:
  - Vision cannot override deterministic state machine
  - Screenshot analysis clearly labeled NON-DETERMINISTIC
  - AI layer reads EngineOutput only; cannot mutate it
  - All inputs validated with Pydantic
  - Rate limiting on screenshot endpoint
"""

from __future__ import annotations

import asyncio
import base64
import copy
import logging
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, File, UploadFile, Request, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from settings import APIConfig, RunnerConfig, AdapterConfig, EngineConfig
from logging_config import setup_logging, get_logger
from live_runner import output_store, LiveRunner

# ─── App Setup ────────────────────────────────────────────────────────────────

setup_logging()
logger = get_logger("api.main")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Start LiveRunner on startup, stop it gracefully on shutdown."""
    runner = LiveRunner(mock_mode=RunnerConfig.MOCK_MODE)
    task = asyncio.create_task(runner.start())
    logger.info(f"LiveRunner started (mock={RunnerConfig.MOCK_MODE})")
    try:
        yield
    finally:
        runner._handle_shutdown()
        try:
            await asyncio.wait_for(task, timeout=5.0)
        except (asyncio.TimeoutError, asyncio.CancelledError):
            task.cancel()
        logger.info("LiveRunner stopped")


app = FastAPI(
    title="ICT Engine v2 — Market Intelligence API",
    description=(
        "Institutional-grade ICT Market Structure Analysis. "
        "Deterministic state machine with AI interpretation layer."
    ),
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=APIConfig.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(GZipMiddleware, minimum_size=1000)

# ─── Request Logging Middleware ───────────────────────────────────────────────

@app.middleware("http")
async def request_logging_middleware(request: Request, call_next):
    correlation_id = str(uuid.uuid4())[:8]
    request.state.correlation_id = correlation_id
    start = time.perf_counter()

    response = await call_next(request)

    elapsed_ms = (time.perf_counter() - start) * 1000
    logger.info(
        f"[{correlation_id}] {request.method} {request.url.path} "
        f"→ {response.status_code} | {elapsed_ms:.1f}ms"
    )
    response.headers["X-Correlation-ID"] = correlation_id
    response.headers["X-Response-Time-Ms"] = f"{elapsed_ms:.1f}"
    return response

# ─── Response Models ──────────────────────────────────────────────────────────

class MarketStateResponse(BaseModel):
    """Validated response model for market state endpoint."""
    symbol: str
    timestamp: Optional[str]
    engine_state: Optional[str]
    htf_bias: Optional[str]
    ltf_bias: Optional[str]
    liquidity_tier: Optional[str]
    compression_active: Optional[bool]
    volatility_regime: Optional[str]
    alignment_score: Optional[float]
    confidence_score: Optional[float]
    suggested_bias: Optional[str]
    invalidation_level: Optional[float]
    narrative: Optional[str]
    reversal_steps_complete: Optional[int]
    ai_interpretation: Optional[str] = None
    is_deterministic: bool = True
    _meta: Optional[Dict[str, Any]] = None

    class Config:
        extra = "allow"


class ScreenshotInterpretationRequest(BaseModel):
    """Request body for screenshot analysis."""
    htf_image_base64: Optional[str] = Field(None, description="HTF chart image (base64)")
    ltf_image_base64: Optional[str] = Field(None, description="LTF chart image (base64)")
    symbol: str = Field(default="UNKNOWN")
    additional_context: Optional[str] = Field(None, max_length=500)


class ScreenshotInterpretationResponse(BaseModel):
    """Response for screenshot analysis — explicitly non-deterministic."""
    mode: str = Field(
        default=APIConfig.SCREENSHOT_MODE_LABEL,
        description="Always NON-DETERMINISTIC for screenshot analysis",
    )
    is_deterministic: bool = False
    warning: str = (
        "This analysis is based on visual chart interpretation by AI. "
        "It does NOT use the deterministic state machine. "
        "Do NOT use for live trading decisions without verification."
    )
    symbol: str
    timestamp: str
    htf_structure: Optional[str] = None
    ltf_structure: Optional[str] = None
    order_blocks_identified: Optional[List[str]] = None
    liquidity_levels_identified: Optional[List[str]] = None
    suggested_bias: Optional[str] = None
    key_levels: Optional[List[float]] = None
    narrative: Optional[str] = None
    ai_confidence_note: Optional[str] = None
    correlation_id: str


class HealthResponse(BaseModel):
    status: str
    engine_running: bool
    last_update: Optional[str]
    update_count: int
    metrics: Dict[str, Any]
    mock_mode: bool
    version: str = "2.0.0"


# ─── Rate Limiting (simple in-memory) ────────────────────────────────────────

_screenshot_request_times: List[float] = []
MAX_SCREENSHOT_RPM = 10  # screenshots per minute


def check_screenshot_rate_limit():
    now = time.time()
    cutoff = now - 60
    while _screenshot_request_times and _screenshot_request_times[0] < cutoff:
        _screenshot_request_times.pop(0)
    if len(_screenshot_request_times) >= MAX_SCREENSHOT_RPM:
        raise HTTPException(
            status_code=429,
            detail=f"Screenshot endpoint rate limited: max {MAX_SCREENSHOT_RPM}/minute",
        )
    _screenshot_request_times.append(now)


# ─── AI Isolation Layer ───────────────────────────────────────────────────────

def freeze_engine_output(output: Dict) -> Dict:
    """
    Return a deep copy of EngineOutput before passing to AI.
    AI receives read-only snapshot. Original is never mutated.
    """
    return copy.deepcopy(output)


async def with_ai_interpretation(output: Dict, correlation_id: str) -> Dict:
    """
    Add AI narrative to a frozen EngineOutput copy.
    AI CANNOT modify any deterministic field.
    Returns new dict with ai_interpretation added.
    """
    if not APIConfig.AI_INTERPRETATION_ENABLED:
        return output

    if not APIConfig.ANTHROPIC_API_KEY:
        logger.warning(f"[{correlation_id}] AI enabled but no API key set")
        return output

    frozen = freeze_engine_output(output)

    try:
        import anthropic
        client = anthropic.Anthropic(api_key=APIConfig.ANTHROPIC_API_KEY)

        prompt = f"""You are analyzing ICT (Inner Circle Trader) market structure output.
Given this deterministic engine analysis, provide a brief 2-3 sentence institutional narrative:

Engine State: {frozen.get('engine_state')}
HTF Bias: {frozen.get('htf_bias')}
LTF Bias: {frozen.get('ltf_bias')}
Confidence Score: {frozen.get('confidence_score')}
Volatility Regime: {frozen.get('volatility_regime')}
Liquidity Tier: {frozen.get('liquidity_tier')}
Compression Active: {frozen.get('compression_active')}
Reversal Steps: {frozen.get('reversal_steps_complete')}/4
Invalidation: {frozen.get('invalidation_level')}

Write a concise, professional narrative suitable for an institutional trader.
Do not add new signals or contradict the deterministic output.
2-3 sentences maximum."""

        message = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=200,
            messages=[{"role": "user", "content": prompt}],
        )

        ai_text = message.content[0].text.strip()

        # Return copy with AI field added — original output unchanged
        result = output.copy()
        result["ai_interpretation"] = ai_text
        return result

    except Exception as e:
        logger.error(f"[{correlation_id}] AI interpretation failed: {e}")
        output_copy = output.copy()
        output_copy["ai_interpretation"] = None
        return output_copy


# ─── Endpoints ────────────────────────────────────────────────────────────────

@app.get("/market_state", response_model=MarketStateResponse)
async def get_market_state(request: Request, include_ai: bool = False):
    """
    Get the latest deterministic engine output.
    Set include_ai=true to append AI narrative (if enabled in config).
    Deterministic fields are never modified by AI.
    """
    correlation_id = getattr(request.state, "correlation_id", "--------")

    latest = output_store.get_latest()
    if not latest:
        raise HTTPException(
            status_code=503,
            detail="No market data available yet. Engine may still be starting up.",
        )

    if include_ai and APIConfig.AI_INTERPRETATION_ENABLED:
        latest = await with_ai_interpretation(latest, correlation_id)

    return JSONResponse(content=latest)


@app.get("/market_state/history")
async def get_market_history(last_n: int = 50):
    """Return rolling history of engine outputs."""
    if last_n < 1 or last_n > 500:
        raise HTTPException(
            status_code=400,
            detail="last_n must be between 1 and 500",
        )
    history = output_store.get_buffer(last_n)
    return {"count": len(history), "items": history}


@app.post(
    "/interpret_screenshot",
    response_model=ScreenshotInterpretationResponse,
)
async def interpret_screenshot(
    request: Request,
    body: ScreenshotInterpretationRequest,
    _rate_limit=Depends(check_screenshot_rate_limit),
):
    """
    AI-based chart screenshot interpretation.

    ⚠️  NON-DETERMINISTIC — Vision analysis only.
    ⚠️  Cannot override or replace the deterministic state machine.
    ⚠️  Do NOT use for live trading without deterministic engine confirmation.

    Accepts base64-encoded chart images.
    Extracts structure, OBs, liquidity levels visually.
    Returns structured interpretation.
    """
    correlation_id = getattr(request.state, "correlation_id", "--------")
    logger.info(
        f"[{correlation_id}] Screenshot interpretation request: "
        f"symbol={body.symbol}, "
        f"htf={'provided' if body.htf_image_base64 else 'none'}, "
        f"ltf={'provided' if body.ltf_image_base64 else 'none'}"
    )

    if not body.htf_image_base64 and not body.ltf_image_base64:
        raise HTTPException(
            status_code=400,
            detail="At least one image (htf_image_base64 or ltf_image_base64) required",
        )

    if not APIConfig.ANTHROPIC_API_KEY:
        raise HTTPException(
            status_code=501,
            detail="AI interpretation not configured. Set ANTHROPIC_API_KEY.",
        )

    try:
        import anthropic
        client = anthropic.Anthropic(api_key=APIConfig.ANTHROPIC_API_KEY)

        content = []

        # Attach HTF image if provided
        if body.htf_image_base64:
            content.append({
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/png",
                    "data": body.htf_image_base64,
                },
            })
            content.append({"type": "text", "text": "Above: HTF (Higher Timeframe) chart."})

        # Attach LTF image if provided
        if body.ltf_image_base64:
            content.append({
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/png",
                    "data": body.ltf_image_base64,
                },
            })
            content.append({"type": "text", "text": "Above: LTF (Lower Timeframe) chart."})

        content.append({
            "type": "text",
            "text": f"""Analyze these ICT market structure charts for {body.symbol}.
{f"Additional context: {body.additional_context}" if body.additional_context else ""}

Respond ONLY with a JSON object containing:
{{
  "htf_structure": "bullish/bearish/ranging + brief description",
  "ltf_structure": "bullish/bearish/ranging + brief description",
  "order_blocks_identified": ["list of OB descriptions with price levels if visible"],
  "liquidity_levels_identified": ["EQH/EQL descriptions with price if visible"],
  "suggested_bias": "long/short/neutral",
  "key_levels": [list of key price levels as numbers if visible],
  "narrative": "2-3 sentence institutional narrative",
  "ai_confidence_note": "brief note on image quality and confidence"
}}

Be conservative. Only report what you can clearly see.
If price levels are not readable, omit them.""",
        })

        response = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=800,
            messages=[{"role": "user", "content": content}],
        )

        # Parse structured response
        import json as json_lib
        raw_text = response.content[0].text.strip()
        # Strip markdown fences if present
        raw_text = raw_text.replace("```json", "").replace("```", "").strip()

        try:
            parsed = json_lib.loads(raw_text)
        except json_lib.JSONDecodeError:
            parsed = {"narrative": raw_text, "ai_confidence_note": "Raw text response"}

        return ScreenshotInterpretationResponse(
            symbol=body.symbol,
            timestamp=datetime.now().isoformat(),
            htf_structure=parsed.get("htf_structure"),
            ltf_structure=parsed.get("ltf_structure"),
            order_blocks_identified=parsed.get("order_blocks_identified"),
            liquidity_levels_identified=parsed.get("liquidity_levels_identified"),
            suggested_bias=parsed.get("suggested_bias"),
            key_levels=parsed.get("key_levels"),
            narrative=parsed.get("narrative"),
            ai_confidence_note=parsed.get("ai_confidence_note"),
            correlation_id=correlation_id,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.exception(f"[{correlation_id}] Screenshot interpretation error: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Screenshot interpretation failed: {str(e)}",
        )


@app.get("/health", response_model=HealthResponse)
async def health_check(request: Request):
    """Health check with runner metrics."""
    latest = output_store.get_latest()
    return HealthResponse(
        status="healthy" if latest else "degraded",
        engine_running=latest is not None,
        last_update=output_store.last_updated.isoformat() if output_store.last_updated else None,
        update_count=output_store.update_count,
        metrics={
            "buffer_items": len(output_store.get_buffer(500)),
            "ai_enabled": APIConfig.AI_INTERPRETATION_ENABLED,
        },
        mock_mode=RunnerConfig.MOCK_MODE,
    )


@app.get("/config")
async def get_config():
    """Return current engine configuration (read-only, no secrets)."""
    return {
        "engine": {
            "atr_period": EngineConfig.ATR_PERIOD,
            "atr_displacement_multiplier": EngineConfig.ATR_DISPLACEMENT_MULTIPLIER,
            "compression_atr_ratio": EngineConfig.COMPRESSION_ATR_RATIO,
            "ob_max_lookback": EngineConfig.OB_MAX_LOOKBACK,
            "ob_min_quality_score": EngineConfig.OB_MIN_QUALITY_SCORE,
            "confidence_weights": EngineConfig.CONFIDENCE_WEIGHTS,
        },
        "adapter": {
            "symbol": AdapterConfig.SYMBOL,
            "htf_timeframe": AdapterConfig.HTF_TIMEFRAME,
            "ltf_timeframe": AdapterConfig.LTF_TIMEFRAME,
            "htf_count": AdapterConfig.HTF_CANDLE_COUNT,
            "ltf_count": AdapterConfig.LTF_CANDLE_COUNT,
        },
        "runner": {
            "poll_interval_s": RunnerConfig.POLL_INTERVAL_SECONDS,
            "buffer_size": RunnerConfig.ROLLING_BUFFER_SIZE,
            "mock_mode": RunnerConfig.MOCK_MODE,
        },
    }


# ─── Exception Handlers ───────────────────────────────────────────────────────

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    correlation_id = getattr(request.state, "correlation_id", "--------")
    logger.exception(f"[{correlation_id}] Unhandled exception: {exc}")
    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal server error",
            "correlation_id": correlation_id,
        },
    )
