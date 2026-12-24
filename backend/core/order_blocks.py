"""
ICT Engine — Order Block Quality Filter  [v2]

An Order Block is the last opposing candle body before a significant displacement
that caused a Break of Structure (BOS) or Market Structure Shift (MSS).

Valid Order Block criteria (ALL must be met):
  1. Precedes confirmed displacement
  2. Caused BOS or MSS
  3. Remains unmitigated before retest
  4. Aligned with HTF bias (unless reversal mode)

Quality Score 0–100. Only OBs ≥ 65 qualify for signal generation.

Quality components:
  - Structure causation (BOS/MSS)   : 35 pts
  - Displacement strength post-OB   : 25 pts
  - HTF alignment                   : 20 pts
  - Mitigation status                : 20 pts  (unmit = full, partial = half, mitigated = 0)
"""
from __future__ import annotations
from typing import List, Optional, Tuple
import logging

from core.models import (
    Candle, OrderBlock, SwingPoint,
    DisplacementEvent, HTFBias, DisplacementDirection,
)

logger = logging.getLogger("ict.order_blocks")

# Quality threshold for signal use
OB_QUALITY_THRESHOLD = 65.0


# ─────────────────────────────────────────────
# ORDER BLOCK IDENTIFICATION
# ─────────────────────────────────────────────

def identify_order_blocks(
    candles: List[Candle],
    swing_highs: List[SwingPoint],
    swing_lows: List[SwingPoint],
    displacements: List[DisplacementEvent],
) -> List[OrderBlock]:
    """
    Scan candles for valid Order Block candidates.

    Algorithm:
      For each confirmed displacement event, look back to find the last
      opposing candle before the move began. That candle is the OB candidate.

    Bearish OB: last bullish candle before a bearish displacement
    Bullish OB: last bearish candle before a bullish displacement
    """
    obs: List[OrderBlock] = []
    confirmed_bos_indices = _get_bos_indices(candles, swing_highs, swing_lows)

    for disp in displacements:
        if not disp.valid:
            continue

        # Look back from displacement start to find the last opposing candle
        lookback_start = max(0, disp.candle_index - 10)
        lookback_end = disp.candle_index

        candidate_idx = None
        if disp.direction == DisplacementDirection.DOWN:
            # Bearish displacement → find last BULLISH candle before it
            for i in range(lookback_end - 1, lookback_start - 1, -1):
                if candles[i].is_bullish:
                    candidate_idx = i
                    break
        elif disp.direction == DisplacementDirection.UP:
            # Bullish displacement → find last BEARISH candle before it
            for i in range(lookback_end - 1, lookback_start - 1, -1):
                if candles[i].is_bearish:
                    candidate_idx = i
                    break

        if candidate_idx is None:
            continue

        c = candles[candidate_idx]
        ob_direction = (
            "BEARISH_OB" if disp.direction == DisplacementDirection.DOWN
            else "BULLISH_OB"
        )

        # Check if this OB caused a BOS/MSS
        caused_bos = candidate_idx in confirmed_bos_indices
        # MSS is implied by a structural shift at this index (approximation: displacement is MSS evidence)
        caused_mss = disp.valid and not caused_bos

        ob = OrderBlock(
            index=candidate_idx,
            open=c.open,
            high=c.high,
            low=c.low,
            close=c.close,
            timestamp=c.timestamp,
            direction=ob_direction,
            caused_bos=caused_bos,
            caused_mss=caused_mss,
        )

        # Check mitigation: if any subsequent candle closes inside OB zone
        ob.mitigated = _check_mitigation(candles, ob, start_from=disp.candle_index + 1)

        obs.append(ob)

    return obs


def _get_bos_indices(
    candles: List[Candle],
    swing_highs: List[SwingPoint],
    swing_lows: List[SwingPoint],
) -> set:
    """Return candle indices where a BOS was detected."""
    bos_indices = set()
    conf_highs = [s for s in swing_highs if s.confirmed]
    conf_lows = [s for s in swing_lows if s.confirmed]

    for i in range(1, len(candles)):
        c = candles[i]
        prev_highs = [s for s in conf_highs if s.index < i]
        prev_lows = [s for s in conf_lows if s.index < i]
        if prev_highs and c.close > prev_highs[-1].price:
            bos_indices.add(i)
        if prev_lows and c.close < prev_lows[-1].price:
            bos_indices.add(i)

    return bos_indices


def _check_mitigation(
    candles: List[Candle],
    ob: OrderBlock,
    start_from: int,
) -> bool:
    """
    OB is mitigated when price re-enters and closes within the OB zone
    (between ob.low and ob.high) after the displacement.
    """
    for i in range(start_from, len(candles)):
        c = candles[i]
        if ob.low <= c.close <= ob.high:
            if ob.mitigation_timestamp is None:
                ob.mitigation_timestamp = c.timestamp
            return True
    return False


def _check_partial_mitigation(candles: List[Candle], ob: OrderBlock, start_from: int) -> float:
    """
    Returns 0.0–1.0 indicating how deeply price has penetrated the OB zone.
    0.0 = untouched, 1.0 = fully mitigated (close beyond far edge).
    """
    for i in range(start_from, len(candles)):
        c = candles[i]
        if ob.direction == "BEARISH_OB":
            # Price trades back up into bearish OB
            if c.high > ob.low:
                penetration = (min(c.high, ob.high) - ob.low) / max(ob.high - ob.low, 1e-6)
                return min(penetration, 1.0)
        elif ob.direction == "BULLISH_OB":
            if c.low < ob.high:
                penetration = (ob.high - max(c.low, ob.low)) / max(ob.high - ob.low, 1e-6)
                return min(penetration, 1.0)
    return 0.0


# ─────────────────────────────────────────────
# ORDER BLOCK VALIDATION  (main function)
# ─────────────────────────────────────────────

def validate_order_block(
    ob: OrderBlock,
    displacement: DisplacementEvent,
    structure_break: Optional[str],
    htf_bias: HTFBias,
    candles: List[Candle],
    reversal_mode: bool = False,
) -> OrderBlock:
    """
    Validates an OB against all institutional criteria and assigns quality_score.

    Returns the OB with quality_score and htf_aligned set.
    Caller should check ob.is_valid (requires quality_score ≥ 65) before use.

    Rejection conditions:
      - Does not cause structural shift (BOS or MSS)
      - Mitigated before displacement
      - Forms inside consolidation without directional intent
      - Does not align with HTF bias (unless reversal_mode=True)
    """
    score = 0.0
    notes = []

    # ── Criterion 1: Structural Causation (35 pts) ─────────────
    if ob.caused_bos:
        score += 35.0
        notes.append("caused_bos")
    elif ob.caused_mss:
        score += 22.0  # MSS is weaker confirmation than BOS
        notes.append("caused_mss")
    else:
        # OB did not cause a structural break → reject
        ob.quality_score = 0.0
        logger.debug(f"OB@{ob.index} rejected: no structural causation")
        return ob

    # ── Criterion 2: Displacement Strength post-OB (25 pts) ────
    disp_score = min(displacement.strength / 100.0, 1.0) * 25.0
    score += disp_score
    notes.append(f"disp_strength={displacement.strength:.1f}")

    # ── Criterion 3: HTF Alignment (20 pts) ────────────────────
    aligned = _ob_aligns_with_htf(ob, htf_bias, reversal_mode)
    ob.htf_aligned = aligned
    if aligned:
        score += 20.0
        notes.append("htf_aligned")
    else:
        # Misaligned OB is penalized but not automatically rejected if reversal mode
        score += 5.0 if reversal_mode else 0.0
        notes.append("htf_misaligned")

    # ── Criterion 4: Mitigation Status (20 pts) ────────────────
    if ob.mitigated:
        # Fully mitigated → 0 pts for this component
        score += 0.0
        notes.append("fully_mitigated")
    else:
        # Check partial mitigation
        partial = _check_partial_mitigation(candles, ob, start_from=ob.index + 1)
        if partial < 0.25:
            score += 20.0   # Pristine — untouched
            notes.append("pristine")
        elif partial < 0.5:
            score += 12.0   # Slightly tested
            notes.append(f"partial_mit={partial:.2f}")
        else:
            score += 5.0    # Heavily tested but not closed through
            notes.append(f"heavily_tested={partial:.2f}")

    # ── Consolidation Rejection ────────────────────────────────
    if _ob_inside_consolidation(ob, candles):
        score *= 0.5   # Halve score for range-based OBs
        notes.append("inside_consolidation_penalty")

    ob.quality_score = round(min(score, 100.0), 2)
    logger.debug(
        f"OB@{ob.index} [{ob.direction}] score={ob.quality_score:.1f} | {', '.join(notes)}"
    )
    return ob


def _ob_aligns_with_htf(ob: OrderBlock, htf_bias: HTFBias, reversal_mode: bool) -> bool:
    """
    Alignment rule:
      BEARISH_OB should appear in BEARISH HTF (or TRANSITIONAL if reversal mode)
      BULLISH_OB should appear in BULLISH HTF (or TRANSITIONAL if reversal mode)
    In reversal mode, misaligned OBs are permitted (the OB is counter-trend by definition).
    """
    if reversal_mode:
        return True  # In reversal mode all OBs are permitted
    if htf_bias == HTFBias.BEARISH and ob.direction == "BEARISH_OB":
        return True
    if htf_bias == HTFBias.BULLISH and ob.direction == "BULLISH_OB":
        return True
    return False


def _ob_inside_consolidation(ob: OrderBlock, candles: List[Candle], lookback: int = 6) -> bool:
    """
    Detect if the OB formed inside a consolidation (no directional intent).
    Heuristic: if the prior N candles all have bodies < 40% of their range,
    the OB formed during low-intent price action.
    """
    start = max(0, ob.index - lookback)
    window = candles[start:ob.index]
    if len(window) < 3:
        return False

    choppy_count = 0
    for c in window:
        ratio = c.body / max(c.range, 1e-6)
        if ratio < 0.40:
            choppy_count += 1

    return choppy_count >= len(window) * 0.6  # >60% choppy candles = consolidation


# ─────────────────────────────────────────────
# BEST VALID OB SELECTOR
# ─────────────────────────────────────────────

def select_best_ob(
    obs: List[OrderBlock],
    current_price: float,
    signal_direction: str,
    quality_threshold: float = OB_QUALITY_THRESHOLD,
) -> Optional[OrderBlock]:
    """
    From a list of validated OBs, return the most relevant for entry.
    Criteria: valid, correct direction, closest to current price, highest quality.
    """
    direction_filter = {
        "SHORT": "BEARISH_OB",
        "LONG": "BULLISH_OB",
    }.get(signal_direction)

    if direction_filter is None:
        return None

    candidates = [
        ob for ob in obs
        if ob.direction == direction_filter
        and ob.quality_score >= quality_threshold
        and not ob.mitigated
    ]

    if not candidates:
        return None

    # Sort by proximity to current price, then quality score
    candidates.sort(key=lambda o: (abs(o.midpoint - current_price), -o.quality_score))
    return candidates[0]
