"""
ICT Engine — Liquidity & Displacement Engine (Part 3)

Liquidity Sweep Detection:
  External sweep = high priority (swing high/low)
  Internal sweep = medium priority (fractals / internal structure)

Displacement Rules:
  strength = abs(close - open) / ATR
  Valid if strength ≥ threshold (default 0.6)

Acceptance:
  N closes beyond level (default N=2)

Repricing Classification:
  HTF BEARISH + LTF UP displacement + no HTF break → REPRICING

Reversal Classification (strict):
  External liquidity taken + HTF protected swing broken + strong displacement + acceptance
"""
from __future__ import annotations
from typing import List, Optional, Tuple
import logging

from core.models import (
    Candle, SwingPoint, LiquidityLevel,
    DisplacementDirection, DisplacementEvent,
    AcceptanceResult, HTFBias, SweepType,
)
from core.technicals import displacement_strength_score

logger = logging.getLogger("ict.liquidity")


# ─────────────────────────────────────────────
# LIQUIDITY LEVEL CONSTRUCTION
# ─────────────────────────────────────────────

def build_liquidity_levels(
    swing_highs: List[SwingPoint],
    swing_lows: List[SwingPoint],
) -> List[LiquidityLevel]:
    """
    External liquidity levels = confirmed swing highs and lows.
    These are the BSL (buy-side liquidity) and SSL (sell-side liquidity) pools.
    """
    levels: List[LiquidityLevel] = []

    for sh in swing_highs:
        if sh.confirmed:
            levels.append(LiquidityLevel(
                price=sh.price,
                level_type="swing_high_external",
                sweep_type=SweepType.EXTERNAL,
                formed_at=sh.timestamp,
            ))

    for sl in swing_lows:
        if sl.confirmed:
            levels.append(LiquidityLevel(
                price=sl.price,
                level_type="swing_low_external",
                sweep_type=SweepType.EXTERNAL,
                formed_at=sl.timestamp,
            ))

    return levels


def detect_internal_liquidity(
    candles: List[Candle],
    lookback: int = 5,
) -> List[LiquidityLevel]:
    """
    Internal liquidity: equal highs / lows within recent price action.
    Defined as: two or more highs within 0.05% of each other (resting orders above).
    """
    levels: List[LiquidityLevel] = []
    if len(candles) < lookback:
        return levels

    tolerance_pct = 0.0005  # 0.05%

    recent = candles[-lookback:]
    highs = [(c.high, c.timestamp) for c in recent]
    lows = [(c.low, c.timestamp) for c in recent]

    # Equal highs detection
    for i in range(len(highs)):
        for j in range(i + 1, len(highs)):
            h1, t1 = highs[i]
            h2, t2 = highs[j]
            if h1 > 0 and abs(h1 - h2) / h1 <= tolerance_pct:
                mid_price = (h1 + h2) / 2
                levels.append(LiquidityLevel(
                    price=mid_price,
                    level_type="equal_highs_internal",
                    sweep_type=SweepType.INTERNAL,
                    formed_at=min(t1, t2),
                ))

    # Equal lows detection
    for i in range(len(lows)):
        for j in range(i + 1, len(lows)):
            l1, t1 = lows[i]
            l2, t2 = lows[j]
            if l1 > 0 and abs(l1 - l2) / l1 <= tolerance_pct:
                mid_price = (l1 + l2) / 2
                levels.append(LiquidityLevel(
                    price=mid_price,
                    level_type="equal_lows_internal",
                    sweep_type=SweepType.INTERNAL,
                    formed_at=min(t1, t2),
                ))

    return levels


# ─────────────────────────────────────────────
# SWEEP DETECTION
# ─────────────────────────────────────────────

def detect_sweep(
    candle: Candle,
    levels: List[LiquidityLevel],
    candle_index: int,
) -> Tuple[bool, Optional[LiquidityLevel]]:
    """
    A sweep occurs when the candle's wick extends beyond a liquidity level
    but closes back on the opposing side (wick sweep, not close through).
    
    High sweeps SSL: high > level + candle closes below level
    Low sweeps BSL:  low  < level + candle closes above level (for swing lows, inverted)
    
    Returns (swept, level_swept).
    Priority: EXTERNAL over INTERNAL.
    """
    best_sweep: Optional[LiquidityLevel] = None

    for level in sorted(levels, key=lambda x: x.liquidity_score, reverse=True):
        if level.swept:
            continue

        # Sweep of swing HIGH (BSL above): wick above, close below
        if level.level_type in ("swing_high_external", "equal_highs_internal"):
            if candle.high > level.price and candle.close < level.price:
                level.swept = True
                level.swept_at = candle.timestamp
                logger.info(
                    f"SWEEP [{level.sweep_type.value}] BSL @ {level.price:.2f} "
                    f"| wick={candle.high:.2f} close={candle.close:.2f}"
                )
                if best_sweep is None or level.liquidity_score > best_sweep.liquidity_score:
                    best_sweep = level

        # Sweep of swing LOW (SSL below): wick below, close above
        elif level.level_type in ("swing_low_external", "equal_lows_internal"):
            if candle.low < level.price and candle.close > level.price:
                level.swept = True
                level.swept_at = candle.timestamp
                logger.info(
                    f"SWEEP [{level.sweep_type.value}] SSL @ {level.price:.2f} "
                    f"| wick={candle.low:.2f} close={candle.close:.2f}"
                )
                if best_sweep is None or level.liquidity_score > best_sweep.liquidity_score:
                    best_sweep = level

    return (best_sweep is not None), best_sweep


# ─────────────────────────────────────────────
# DISPLACEMENT DETECTION
# ─────────────────────────────────────────────

DISPLACEMENT_THRESHOLD = 0.6   # abs(close-open)/ATR threshold


def detect_displacement(
    candle: Candle,
    atr: float,
    candle_index: int,
    threshold: float = DISPLACEMENT_THRESHOLD,
) -> DisplacementEvent:
    """
    Displacement: a strong-bodied candle relative to ATR.
    Direction is determined by candle body direction.
    """
    if atr == 0:
        atr = max(candle.range, 1e-6)  # Guard against zero ATR

    raw_ratio = abs(candle.close - candle.open) / atr
    direction = (
        DisplacementDirection.UP if candle.is_bullish
        else DisplacementDirection.DOWN if candle.is_bearish
        else DisplacementDirection.NONE
    )
    valid = raw_ratio >= threshold and direction != DisplacementDirection.NONE

    if valid:
        logger.debug(
            f"DISPLACEMENT [{direction.value}] idx={candle_index} "
            f"ratio={raw_ratio:.3f} atr={atr:.4f}"
        )

    return DisplacementEvent(
        candle_index=candle_index,
        direction=direction,
        strength=displacement_strength_score(raw_ratio),
        raw_ratio=raw_ratio,
        atr_at_event=atr,
        timestamp=candle.timestamp,
        valid=valid,
    )


# ─────────────────────────────────────────────
# ACCEPTANCE CONFIRMATION
# ─────────────────────────────────────────────

def check_acceptance(
    candles: List[Candle],
    level: float,
    direction: DisplacementDirection,
    n_required: int = 2,
) -> AcceptanceResult:
    """
    Acceptance: at least N closes on the other side of the level.
    For UP displacement: N closes above level.
    For DOWN displacement: N closes below level.
    Uses the most recent `n_required + 2` candles for efficiency.
    """
    window = candles[-(n_required + 2):]
    closes_beyond = 0

    for c in window:
        if direction == DisplacementDirection.UP and c.close > level:
            closes_beyond += 1
        elif direction == DisplacementDirection.DOWN and c.close < level:
            closes_beyond += 1

    confirmed = closes_beyond >= n_required

    if confirmed:
        logger.debug(
            f"ACCEPTANCE confirmed @ {level:.2f} | {closes_beyond}/{n_required} closes"
        )

    return AcceptanceResult(
        level=level,
        direction=direction,
        closes_beyond=closes_beyond,
        required=n_required,
        confirmed=confirmed,
    )


# ─────────────────────────────────────────────
# REPRICING vs REVERSAL CLASSIFIER
# ─────────────────────────────────────────────

def classify_displacement_intent(
    htf_bias: HTFBias,
    displacement: DisplacementEvent,
    htf_protected_swing_broken: bool,
    external_liquidity_swept: bool,
    acceptance: AcceptanceResult,
) -> Tuple[bool, bool]:
    """
    Returns (is_repricing, is_reversal).
    These are MUTUALLY EXCLUSIVE.

    REPRICING:
      HTF bias exists + LTF displacement opposes it + NO HTF break

    REVERSAL:
      External liquidity taken + HTF protected swing broken + displacement + acceptance

    MSS ≠ CISD: A Market Structure Shift is not the same as Change in State of Delivery.
    We classify repricing (MSS only) separately from reversal (CISD + all conditions).
    """
    is_repricing = False
    is_reversal = False

    if not displacement.valid:
        return False, False

    # Repricing condition
    opposing_up = (htf_bias == HTFBias.BEARISH and displacement.direction == DisplacementDirection.UP)
    opposing_down = (htf_bias == HTFBias.BULLISH and displacement.direction == DisplacementDirection.DOWN)

    if (opposing_up or opposing_down) and not htf_protected_swing_broken:
        is_repricing = True
        logger.info(
            f"REPRICING classified | bias={htf_bias.value} disp={displacement.direction.value}"
        )

    # Reversal condition (stricter)
    if (
        external_liquidity_swept
        and htf_protected_swing_broken
        and displacement.valid
        and acceptance.confirmed
    ):
        is_reversal = True
        is_repricing = False  # Reversal supersedes repricing
        logger.info("REVERSAL classified | all four conditions met")

    return is_repricing, is_reversal
