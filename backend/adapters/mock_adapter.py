"""
adapters/mock_adapter.py
─────────────────────────
Deterministic synthetic candle data generator for all 3 timeframe layers.

Generates OHLCV candle sequences in core.models.Candle format.
No external dependencies — fully self-contained.

Five built-in scenarios:
  trending_bullish  — Upward trend with normal volatility
  trending_bearish  — Downward trend with normal volatility
  ranging           — Sideways price action
  high_volatility   — Large intraday swings
  compression       — Tight range, low volatility

Minimum candle counts per layer (matching timeframe_controller requirements):
  SWING:    HTF=55 (1D),  LTF=110 (1H)
  INTRADAY: HTF=65 (4H),  LTF=130 (15m)
  SCALP:    HTF=85 (1H),  LTF=160 (5m)
"""
from __future__ import annotations

import random
import time
from typing import Dict, List

from core.models import Candle, Timeframe


# ── Timeframe interval in milliseconds ───────────────────────────────────────

_TF_MS: Dict[Timeframe, int] = {
    Timeframe.D1:  24 * 60 * 60 * 1000,
    Timeframe.H4:   4 * 60 * 60 * 1000,
    Timeframe.H1:       60 * 60 * 1000,
    Timeframe.M15:      15 * 60 * 1000,
    Timeframe.M5:        5 * 60 * 1000,
    Timeframe.M1:            60 * 1000,
}

# ── Scenario parameters ───────────────────────────────────────────────────────

SCENARIOS: Dict[str, Dict] = {
    "trending_bullish":  {"base": 22000.0, "trend":  0.00020, "vol": 0.00120},
    "trending_bearish":  {"base": 22000.0, "trend": -0.00020, "vol": 0.00120},
    "ranging":           {"base": 22000.0, "trend":  0.00000, "vol": 0.00080},
    "high_volatility":   {"base": 22000.0, "trend":  0.00000, "vol": 0.00300},
    "compression":       {"base": 22000.0, "trend":  0.00000, "vol": 0.00030},
}

# ── Minimum candle counts (must satisfy timeframe_controller MIN_*_CANDLES) ──

_LAYER_COUNTS: Dict[str, Dict[str, int]] = {
    "SWING":    {"htf": 55,  "ltf": 110},
    "INTRADAY": {"htf": 65,  "ltf": 130},
    "SCALP":    {"htf": 85,  "ltf": 160},
}

_LAYER_TIMEFRAMES: Dict[str, Dict[str, Timeframe]] = {
    "SWING":    {"htf": Timeframe.D1,  "ltf": Timeframe.H1},
    "INTRADAY": {"htf": Timeframe.H4,  "ltf": Timeframe.M15},
    "SCALP":    {"htf": Timeframe.H1,  "ltf": Timeframe.M5},
}


# ── Core generator ────────────────────────────────────────────────────────────

def generate_candles(
    count: int,
    timeframe: Timeframe,
    base_price: float,
    trend: float,
    volatility: float,
    seed: int,
    seed_offset: int = 0,
) -> List[Candle]:
    """
    Generate a deterministic list of OHLCV candles.

    Args:
        count       : Number of candles to generate
        timeframe   : Candle timeframe (determines timestamp spacing)
        base_price  : Starting price
        trend       : Per-bar trend factor (fractional, e.g. 0.0002)
        volatility  : Intrabar volatility (fractional std dev)
        seed        : Base random seed for reproducibility
        seed_offset : Additional offset to differentiate layer/timeframe seeds

    Returns:
        List[Candle] — ordered oldest-to-newest, timestamps anchored to now.
    """
    rng = random.Random(seed + seed_offset)
    interval_ms = _TF_MS.get(timeframe, 5 * 60 * 1000)
    now_ms = int(time.time() * 1000)

    candles: List[Candle] = []
    price = max(base_price, 1.0)

    for i in range(count):
        ts = now_ms - interval_ms * (count - i)

        open_p = price
        change = rng.gauss(trend, volatility) * price
        close_p = max(open_p + change, 1.0)

        intra_range = abs(rng.gauss(0, volatility * 0.5)) * price
        high_p = max(open_p, close_p) + intra_range * rng.random()
        low_p  = min(open_p, close_p) - intra_range * rng.random()
        low_p  = max(low_p, 1.0)

        volume = max(abs(rng.gauss(500_000, 100_000)), 1.0)

        candles.append(Candle(
            timestamp=int(ts),
            open=round(open_p, 2),
            high=round(high_p, 2),
            low=round(low_p, 2),
            close=round(close_p, 2),
            volume=round(volume, 0),
            timeframe=timeframe,
        ))
        price = close_p

    return candles


# ── Public API ────────────────────────────────────────────────────────────────

def get_mock_candle_data(
    scenario: str = "trending_bullish",
    seed: int = 42,
) -> Dict[str, Dict[str, List[Candle]]]:
    """
    Return candle data for all 3 timeframe layers in MultiLayerOrchestrator format.

    Returns:
        {
            "SWING":    {"htf": [...Candle], "ltf": [...Candle]},
            "INTRADAY": {"htf": [...Candle], "ltf": [...Candle]},
            "SCALP":    {"htf": [...Candle], "ltf": [...Candle]},
        }
    """
    params = SCENARIOS.get(scenario, SCENARIOS["trending_bullish"])
    base  = params["base"]
    trend = params["trend"]
    vol   = params["vol"]

    result: Dict[str, Dict[str, List[Candle]]] = {}
    offset = 0

    for layer_name in ("SWING", "INTRADAY", "SCALP"):
        counts = _LAYER_COUNTS[layer_name]
        tfs    = _LAYER_TIMEFRAMES[layer_name]

        result[layer_name] = {
            "htf": generate_candles(
                counts["htf"], tfs["htf"],
                base, trend, vol, seed, seed_offset=offset,
            ),
            "ltf": generate_candles(
                counts["ltf"], tfs["ltf"],
                base, trend, vol, seed, seed_offset=offset + 1000,
            ),
        }
        offset += 2000

    return result
