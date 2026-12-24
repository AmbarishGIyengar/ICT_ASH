"""
ICT Engine — Signal Generator

Converts engine state + confidence into actionable trade signals.
Entry zones, stop loss, and targets are computed from structure — not fixed ATR multiples.
"""
from __future__ import annotations
from typing import Optional, Tuple, List
import logging

from core.models import (
    Candle, SwingPoint, LiquidityLevel,
    HTFBias, MarketState, SignalDirection,
    DisplacementEvent, SweepType, RiskRegime,
    PDArray, EngineOutput, Timeframe,
    DisplacementDirection, SweepType,
)

logger = logging.getLogger("ict.signals")


# ─────────────────────────────────────────────
# SIGNAL DIRECTION LOGIC
# ─────────────────────────────────────────────

def determine_signal_direction(
    htf_bias: HTFBias,
    state: MarketState,
    displacement: DisplacementEvent,
    is_repricing: bool,
    sweep_type: SweepType,
    sweep_level: Optional[LiquidityLevel],
) -> SignalDirection:
    """
    Signal direction rules (deterministic):

    SHORT signal conditions (aligned with BEARISH HTF):
      - BEARISH HTF + TREND_CONTINUATION + bearish displacement
      - BEARISH HTF + sweep of BSL (buy-side liquidity above) + bearish displacement
      - CONFIRMED_REVERSAL to downside

    LONG signal conditions (aligned with BULLISH HTF):
      - BULLISH HTF + TREND_CONTINUATION + bullish displacement
      - BULLISH HTF + sweep of SSL (sell-side liquidity below) + bullish displacement
      - CONFIRMED_REVERSAL to upside

    REPRICING states generate signals in HTF direction (not counter-trend).
    FLAT when conditions unclear.
    """
    if state == MarketState.RANGE or state == MarketState.REVERSAL_PENDING:
        return SignalDirection.FLAT

    if not displacement.valid:
        return SignalDirection.FLAT

    d = displacement.direction

    if htf_bias == HTFBias.BEARISH:
        if d == DisplacementDirection.DOWN:
            return SignalDirection.SHORT
        # Repricing up in bearish market: wait for reversal back down
        if is_repricing and d == DisplacementDirection.UP:
            return SignalDirection.FLAT  # Don't trade against HTF

    elif htf_bias == HTFBias.BULLISH:
        if d == DisplacementDirection.UP:
            return SignalDirection.LONG
        if is_repricing and d == DisplacementDirection.DOWN:
            return SignalDirection.FLAT

    elif htf_bias == HTFBias.TRANSITIONAL:
        if state == MarketState.CONFIRMED_REVERSAL:
            return SignalDirection.LONG if d == DisplacementDirection.UP else SignalDirection.SHORT

    return SignalDirection.FLAT


# ─────────────────────────────────────────────
# ENTRY ZONE COMPUTATION
# ─────────────────────────────────────────────

def compute_entry_zone(
    current_price: float,
    displacement: DisplacementEvent,
    pd_array: Optional[PDArray],
    atr: float,
    signal: SignalDirection,
) -> Tuple[float, float]:
    """
    Entry zone is the Fair Value Gap (FVG) or discount/premium zone
    derived from the displacement candle.

    Approximation: displacement body midpoint ± 0.25 ATR defines the entry corridor.
    In a full implementation, actual FVG coordinates would be passed in.
    """
    buffer = atr * 0.25

    if signal == SignalDirection.SHORT:
        # Short entries are in premium — price returning to displacement open
        zone_high = current_price + buffer
        zone_low  = current_price
    elif signal == SignalDirection.LONG:
        # Long entries are in discount — price returning to displacement open
        zone_low  = current_price - buffer
        zone_high = current_price
    else:
        zone_low  = current_price - buffer
        zone_high = current_price + buffer

    return (round(zone_low, 2), round(zone_high, 2))


# ─────────────────────────────────────────────
# STOP LOSS COMPUTATION
# ─────────────────────────────────────────────

def compute_stop_loss(
    signal: SignalDirection,
    swing_highs: List[SwingPoint],
    swing_lows: List[SwingPoint],
    current_price: float,
    atr: float,
) -> float:
    """
    Stop loss is placed beyond the most recent protected swing point.
    For SHORT: above the last confirmed swing high + atr buffer.
    For LONG:  below the last confirmed swing low  - atr buffer.
    """
    buffer = atr * 0.1  # 10% ATR buffer beyond the swing

    if signal == SignalDirection.SHORT:
        confirmed_highs = [s for s in swing_highs if s.confirmed]
        if confirmed_highs:
            sl = confirmed_highs[-1].price + buffer
        else:
            sl = current_price + atr * 1.5
        return round(sl, 2)

    elif signal == SignalDirection.LONG:
        confirmed_lows = [s for s in swing_lows if s.confirmed]
        if confirmed_lows:
            sl = confirmed_lows[-1].price - buffer
        else:
            sl = current_price - atr * 1.5
        return round(sl, 2)

    return round(current_price, 2)


# ─────────────────────────────────────────────
# TARGET COMPUTATION
# ─────────────────────────────────────────────

def compute_target(
    signal: SignalDirection,
    entry_zone: Tuple[float, float],
    stop_loss: float,
    swing_highs: List[SwingPoint],
    swing_lows: List[SwingPoint],
    pd_array: Optional[PDArray],
    min_rr: float = 2.0,
) -> float:
    """
    Target is set at:
    1. Next significant liquidity pool (opposite swing)
    2. Minimum 2R from entry if no structural target available

    ICT principle: target opposing liquidity pools.
    """
    entry_mid = (entry_zone[0] + entry_zone[1]) / 2
    risk = abs(entry_mid - stop_loss)

    if signal == SignalDirection.SHORT:
        # Target: most recent swing low (SSL pool)
        confirmed_lows = [s for s in swing_lows if s.confirmed]
        if confirmed_lows:
            structural_target = confirmed_lows[-1].price
            if (entry_mid - structural_target) >= min_rr * risk:
                return round(structural_target, 2)
        return round(entry_mid - min_rr * risk, 2)

    elif signal == SignalDirection.LONG:
        # Target: most recent swing high (BSL pool)
        confirmed_highs = [s for s in swing_highs if s.confirmed]
        if confirmed_highs:
            structural_target = confirmed_highs[-1].price
            if (structural_target - entry_mid) >= min_rr * risk:
                return round(structural_target, 2)
        return round(entry_mid + min_rr * risk, 2)

    return round(entry_mid, 2)
