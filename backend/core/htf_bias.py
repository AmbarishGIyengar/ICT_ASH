"""
ICT Engine — HTF Bias Engine (Part 1)
Deterministic swing detection and protected swing bias logic.

Rules:
  Swing High: H[t] > H[t-1] AND H[t] > H[t+1]
  Swing Low:  L[t] < L[t-1] AND L[t] < L[t+1]

HTF_BIAS = BULLISH  if SHₙ > SHₙ₋₁ AND SLₙ > SLₙ₋₁ AND last_displacement = UP
HTF_BIAS = BEARISH  if SHₙ < SHₙ₋₁ AND SLₙ < SLₙ₋₁ AND last_displacement = DOWN
HTF_BIAS = TRANSITIONAL otherwise (no bias flip without protected swing violation)
"""
from __future__ import annotations
from typing import List, Tuple, Optional
import logging

from core.models import (
    Candle, SwingPoint, StructureContext,
    HTFBias, DisplacementDirection,
)

logger = logging.getLogger("ict.htf_bias")


# ─────────────────────────────────────────────
# SWING DETECTION
# ─────────────────────────────────────────────

def detect_swing_highs(candles: List[Candle]) -> List[SwingPoint]:
    """
    Classic 3-bar swing high: H[t] > H[t-1] AND H[t] > H[t+1]
    Returns list of confirmed swing highs (by index).
    NOTE: last candle can never be confirmed (needs right neighbor).
    """
    swings: List[SwingPoint] = []
    n = len(candles)
    for i in range(1, n - 1):
        if candles[i].high > candles[i - 1].high and candles[i].high > candles[i + 1].high:
            sp = SwingPoint(
                index=i,
                price=candles[i].high,
                timestamp=candles[i].timestamp,
                is_high=True,
                confirmed=True,
            )
            swings.append(sp)
    return swings


def detect_swing_lows(candles: List[Candle]) -> List[SwingPoint]:
    """
    Classic 3-bar swing low: L[t] < L[t-1] AND L[t] < L[t+1]
    """
    swings: List[SwingPoint] = []
    n = len(candles)
    for i in range(1, n - 1):
        if candles[i].low < candles[i - 1].low and candles[i].low < candles[i + 1].low:
            sp = SwingPoint(
                index=i,
                price=candles[i].low,
                timestamp=candles[i].timestamp,
                is_high=False,
                confirmed=True,
            )
            swings.append(sp)
    return swings


def detect_all_swings(candles: List[Candle]) -> Tuple[List[SwingPoint], List[SwingPoint]]:
    """Returns (swing_highs, swing_lows)."""
    return detect_swing_highs(candles), detect_swing_lows(candles)


# ─────────────────────────────────────────────
# PROTECTED SWING LOGIC
# ─────────────────────────────────────────────

def mark_protected_swings(
    swing_highs: List[SwingPoint],
    swing_lows: List[SwingPoint],
) -> Tuple[List[SwingPoint], List[SwingPoint]]:
    """
    The most recent confirmed swing high and swing low are 'protected' —
    they define the current structural boundary. Bias cannot flip without
    breaking them.
    """
    if swing_highs:
        swing_highs[-1].protected = True
    if swing_lows:
        swing_lows[-1].protected = True
    return swing_highs, swing_lows


# ─────────────────────────────────────────────
# HTF BIAS COMPUTATION
# ─────────────────────────────────────────────

def compute_htf_bias(
    context: StructureContext,
    current_price: float,
) -> HTFBias:
    """
    Strictly applies the three-condition HTF bias formula.

    BULLISH: SHₙ > SHₙ₋₁ AND SLₙ > SLₙ₋₁ AND last_displacement = UP
    BEARISH: SHₙ < SHₙ₋₁ AND SLₙ < SLₙ₋₁ AND last_displacement = DOWN
    TRANSITIONAL: conditions not met — bias preserved (caller must track last known bias)
    """
    sh_n = context.sh_current
    sh_n1 = context.sh_previous
    sl_n = context.sl_current
    sl_n1 = context.sl_previous
    disp = context.last_displacement_direction

    # All four swings must exist for a definitive bias
    if not all([sh_n, sh_n1, sl_n, sl_n1]):
        logger.debug("Insufficient swing data for bias — returning TRANSITIONAL")
        return HTFBias.TRANSITIONAL

    bullish_structure = (sh_n.price > sh_n1.price) and (sl_n.price > sl_n1.price)
    bearish_structure = (sh_n.price < sh_n1.price) and (sl_n.price < sl_n1.price)

    if bullish_structure and disp == DisplacementDirection.UP:
        logger.info(
            f"HTF BULLISH | SH: {sh_n1.price:.2f}→{sh_n.price:.2f} | "
            f"SL: {sl_n1.price:.2f}→{sl_n.price:.2f}"
        )
        return HTFBias.BULLISH

    if bearish_structure and disp == DisplacementDirection.DOWN:
        logger.info(
            f"HTF BEARISH | SH: {sh_n1.price:.2f}→{sh_n.price:.2f} | "
            f"SL: {sl_n1.price:.2f}→{sl_n.price:.2f}"
        )
        return HTFBias.BEARISH

    return HTFBias.TRANSITIONAL


# ─────────────────────────────────────────────
# STRUCTURE CONTEXT BUILDER
# ─────────────────────────────────────────────

def build_structure_context(
    swing_highs: List[SwingPoint],
    swing_lows: List[SwingPoint],
    last_displacement: DisplacementDirection,
) -> StructureContext:
    """
    Extract the most recent two confirmed swing highs and lows.
    """
    ctx = StructureContext(
        last_displacement_direction=last_displacement,
    )

    confirmed_highs = [s for s in swing_highs if s.confirmed]
    confirmed_lows = [s for s in swing_lows if s.confirmed]

    if len(confirmed_highs) >= 1:
        ctx.sh_current = confirmed_highs[-1]
    if len(confirmed_highs) >= 2:
        ctx.sh_previous = confirmed_highs[-2]
    if len(confirmed_lows) >= 1:
        ctx.sl_current = confirmed_lows[-1]
    if len(confirmed_lows) >= 2:
        ctx.sl_previous = confirmed_lows[-2]

    return ctx


# ─────────────────────────────────────────────
# BOS / CHOCH DETECTION (deterministic)
# ─────────────────────────────────────────────

def detect_bos(
    candles: List[Candle],
    swing_highs: List[SwingPoint],
    swing_lows: List[SwingPoint],
    current_index: int,
) -> Optional[str]:
    """
    Break of Structure:
    - Bullish BOS: close > most recent swing high
    - Bearish BOS: close < most recent swing low

    Returns "BULLISH_BOS", "BEARISH_BOS", or None.
    Does NOT classify as CISD — that is a separate concept.
    """
    if current_index < 0 or current_index >= len(candles):
        return None

    close = candles[current_index].close
    confirmed_highs = [s for s in swing_highs if s.confirmed and s.index < current_index]
    confirmed_lows = [s for s in swing_lows if s.confirmed and s.index < current_index]

    if confirmed_highs and close > confirmed_highs[-1].price:
        return "BULLISH_BOS"
    if confirmed_lows and close < confirmed_lows[-1].price:
        return "BEARISH_BOS"
    return None
