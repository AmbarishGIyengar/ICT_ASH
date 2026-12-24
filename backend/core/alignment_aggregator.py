"""
core/alignment_aggregator.py
──────────────────────────────
Multi-Layer Alignment Aggregator  [v2 Extension — Phases 2, 3, 4]

Phase 2 — Alignment Classification:
  Classifies the relationship between SWING, INTRADAY, SCALP layers.
  Six mutually exclusive classifications, evaluated in strict priority order.

Phase 3 — Stack Confidence:
  Weighted average of layer confidences with alignment-based multipliers.
  SWING=0.5, INTRADAY=0.3, SCALP=0.2. Clamped 0–100. No randomness.

Phase 4 — Expectation Health Propagation:
  Thesis health downgrades alignment classification BEFORE multipliers apply.
  A FAILED SWING layer cannot produce FULL alignment.
  A WEAKENING layer downgrades FULL → PARTIAL.

DETERMINISM GUARANTEES:
  - All classification logic is pure function — same inputs always produce same output
  - No external state, no time-dependent logic, no randomness
  - Alignment multipliers are constants — no dynamic adjustment
  - Health propagation only DOWNGRADES classification — never upgrades
  - Stack confidence is clamped [0, 100] — never negative, never above 100

ARCHITECTURAL BOUNDARIES:
  - Receives LayerOutput objects (frozen dataclasses) — READ ONLY
  - Never calls any engine method
  - Never modifies LayerOutput fields
  - Never shares state with TimeframePairController
  - StackOutput is the ONLY outbound contract from this module
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Set, Tuple

from core.models import HTFBias, MarketState, StructureAlignment
from core.timeframe_controller import LayerOutput, ThesisHealth, LAYER_NAMES

logger = logging.getLogger("ict.alignment_aggregator")


# ─────────────────────────────────────────────────────────────────────────────
# ALIGNMENT CLASSIFICATIONS
# ─────────────────────────────────────────────────────────────────────────────

class AlignmentClassification(str, Enum):
    """
    Six mutually exclusive multi-layer alignment states.
    Evaluated in strict priority order within classify_alignment().

    Priority (highest → lowest):
      1. FULL_BULLISH_ALIGNMENT    — All 3 layers: bullish bias + trend continuation + healthy
      2. FULL_BEARISH_ALIGNMENT    — All 3 layers: bearish bias + trend continuation + healthy
      3. COUNTER_REPRICING         — Higher layer bearish/bullish, lower layer repricing opposite
      4. PARTIAL_ALIGNMENT         — Exactly 2 of 3 layers directionally consistent
      5. MULTI_LAYER_CONFLICT      — Opposite bias across layers
      6. NEUTRAL_STACK             — Mixed signals + compression/no displacement
    """
    FULL_BULLISH_ALIGNMENT = "FULL_BULLISH_ALIGNMENT"
    FULL_BEARISH_ALIGNMENT = "FULL_BEARISH_ALIGNMENT"
    PARTIAL_ALIGNMENT = "PARTIAL_ALIGNMENT"
    COUNTER_REPRICING = "COUNTER_REPRICING"
    MULTI_LAYER_CONFLICT = "MULTI_LAYER_CONFLICT"
    NEUTRAL_STACK = "NEUTRAL_STACK"


# ─────────────────────────────────────────────────────────────────────────────
# STACK CONFIDENCE WEIGHTS (Phase 3)
# ─────────────────────────────────────────────────────────────────────────────

LAYER_WEIGHTS: Dict[str, float] = {
    "SWING": 0.5,
    "INTRADAY": 0.3,
    "SCALP": 0.2,
}

# Verify weights sum to 1.0
_WEIGHT_SUM = sum(LAYER_WEIGHTS.values())
assert abs(_WEIGHT_SUM - 1.0) < 1e-9, f"Layer weights must sum to 1.0, got {_WEIGHT_SUM}"

# Alignment multipliers applied to weighted-average confidence
ALIGNMENT_MULTIPLIERS: Dict[AlignmentClassification, float] = {
    AlignmentClassification.FULL_BULLISH_ALIGNMENT: 1.0,     # No reduction
    AlignmentClassification.FULL_BEARISH_ALIGNMENT: 1.0,     # No reduction
    AlignmentClassification.PARTIAL_ALIGNMENT: 0.80,          # -20%
    AlignmentClassification.COUNTER_REPRICING: 0.65,          # -35%
    AlignmentClassification.MULTI_LAYER_CONFLICT: 0.40,       # -60%
    AlignmentClassification.NEUTRAL_STACK: 0.70,              # -30%
}

# Per-layer penalty when thesis_health = FAILED
FAILED_THESIS_CONFIDENCE_PENALTY = 15.0   # percentage points


# ─────────────────────────────────────────────────────────────────────────────
# INTERNAL CLASSIFICATION HELPERS
# ─────────────────────────────────────────────────────────────────────────────

# States that count as "trend continuation" for FULL alignment check
_TREND_STATES: Set[MarketState] = {
    MarketState.TREND_CONTINUATION,
    MarketState.CONFIRMED_REVERSAL,  # Reversal confirmed = new trend direction
}

# States that indicate structural challenge (used in COUNTER_REPRICING)
_REPRICING_STATES: Set[MarketState] = {
    MarketState.REPRICING,
    MarketState.INTERNAL_SHIFT,
}


def _is_trending_state(state: MarketState) -> bool:
    return state in _TREND_STATES


def _is_repricing_state(state: MarketState) -> bool:
    return state in _REPRICING_STATES


def _directional_bias(layer: LayerOutput) -> Optional[str]:
    """Returns 'BULLISH', 'BEARISH', or None if TRANSITIONAL."""
    if layer.htf_bias == HTFBias.BULLISH:
        return "BULLISH"
    elif layer.htf_bias == HTFBias.BEARISH:
        return "BEARISH"
    return None


def _layers_all_directional_bias(
    layers: Dict[str, LayerOutput], direction: str
) -> bool:
    """True if ALL present layers have the specified HTF bias."""
    for layer in layers.values():
        if _directional_bias(layer) != direction:
            return False
    return True


def _layers_all_trending(layers: Dict[str, LayerOutput]) -> bool:
    """True if ALL present layers are in a trending/continuation state."""
    for layer in layers.values():
        if not _is_trending_state(layer.state):
            return False
    return True


def _layers_no_failed_thesis(layers: Dict[str, LayerOutput]) -> bool:
    """True if NO layer has FAILED thesis health."""
    for layer in layers.values():
        if layer.thesis_health == ThesisHealth.FAILED:
            return False
    return True


def _count_directional_bias(layers: Dict[str, LayerOutput], direction: str) -> int:
    """Count layers matching the given direction."""
    return sum(1 for l in layers.values() if _directional_bias(l) == direction)


def _has_opposite_biases(layers: Dict[str, LayerOutput]) -> bool:
    """True if at least one BULLISH and one BEARISH layer coexist."""
    biases = {_directional_bias(l) for l in layers.values()}
    return "BULLISH" in biases and "BEARISH" in biases


def _has_compression_any_layer(layers: Dict[str, LayerOutput]) -> bool:
    """True if any layer's volatility regime indicates compression."""
    from core.models import VolatilityRegimeV2
    for layer in layers.values():
        if layer.engine_output.volatility_regime_v2 == VolatilityRegimeV2.COMPRESSED:
            return True
    return False


def _has_displacement_any_layer(layers: Dict[str, LayerOutput]) -> bool:
    """True if any layer shows a valid displacement."""
    for layer in layers.values():
        if layer.engine_output.displacement:
            return True
    return False


# ─────────────────────────────────────────────────────────────────────────────
# PHASE 4 — EXPECTATION HEALTH PROPAGATION (applied BEFORE classification)
# ─────────────────────────────────────────────────────────────────────────────

def apply_health_propagation(
    raw_classification: AlignmentClassification,
    layers: Dict[str, LayerOutput],
) -> AlignmentClassification:
    """
    Phase 4: Downgrade alignment classification based on thesis health.

    Rules (applied in order, stops at first downgrade):

    Rule 1 — SWING FAILED blocks FULL:
      If SWING thesis_health == FAILED:
        FULL_BULLISH_ALIGNMENT  → PARTIAL_ALIGNMENT
        FULL_BEARISH_ALIGNMENT  → PARTIAL_ALIGNMENT
      Rationale: The dominant macro layer has failed — full alignment is impossible.

    Rule 2 — ANY layer WEAKENING downgrades FULL → PARTIAL:
      If any layer thesis_health == WEAKENING:
        FULL_BULLISH_ALIGNMENT  → PARTIAL_ALIGNMENT
        FULL_BEARISH_ALIGNMENT  → PARTIAL_ALIGNMENT
      Rationale: One weakening condition undermines the confidence of full stack.

    Rule 3 — SWING FAILED downgrades PARTIAL → MULTI_LAYER_CONFLICT:
      If SWING == FAILED and classification was already downgraded to PARTIAL:
        PARTIAL → MULTI_LAYER_CONFLICT
      Rationale: Without a valid swing layer, even partial agreement is unreliable.

    NO UPGRADE RULE: Health propagation only downgrades. Never upgrades.
    This function does not mutate any LayerOutput.
    """
    classification = raw_classification

    swing_layer = layers.get("SWING")
    swing_health = swing_layer.thesis_health if swing_layer else ThesisHealth.FAILED

    any_weakening = any(
        l.thesis_health == ThesisHealth.WEAKENING for l in layers.values()
    )

    is_full = classification in (
        AlignmentClassification.FULL_BULLISH_ALIGNMENT,
        AlignmentClassification.FULL_BEARISH_ALIGNMENT,
    )

    # Rule 1: SWING FAILED blocks FULL alignment
    if swing_health == ThesisHealth.FAILED and is_full:
        logger.info(
            f"HEALTH PROPAGATION: SWING=FAILED → downgrade {classification.value} → PARTIAL_ALIGNMENT"
        )
        classification = AlignmentClassification.PARTIAL_ALIGNMENT

    # Rule 2: ANY WEAKENING downgrades FULL → PARTIAL
    elif any_weakening and is_full:
        weakening_layers = [
            name for name, l in layers.items()
            if l.thesis_health == ThesisHealth.WEAKENING
        ]
        logger.info(
            f"HEALTH PROPAGATION: WEAKENING layers={weakening_layers} → "
            f"downgrade {classification.value} → PARTIAL_ALIGNMENT"
        )
        classification = AlignmentClassification.PARTIAL_ALIGNMENT

    # Rule 3: SWING FAILED + already PARTIAL → MULTI_LAYER_CONFLICT
    if (swing_health == ThesisHealth.FAILED
            and classification == AlignmentClassification.PARTIAL_ALIGNMENT):
        logger.info(
            "HEALTH PROPAGATION: SWING=FAILED + PARTIAL → MULTI_LAYER_CONFLICT"
        )
        classification = AlignmentClassification.MULTI_LAYER_CONFLICT

    return classification


# ─────────────────────────────────────────────────────────────────────────────
# PHASE 2 — ALIGNMENT CLASSIFICATION (deterministic, pure function)
# ─────────────────────────────────────────────────────────────────────────────

def classify_alignment(layers: Dict[str, LayerOutput]) -> AlignmentClassification:
    """
    Classify multi-layer alignment from LayerOutput map.
    Phase 4 health propagation is applied internally before returning.

    Evaluation order (strict priority — first match wins):
    ────────────────────────────────────────────────────────
    1. FULL_BULLISH_ALIGNMENT
       ALL layers present: HTF_BIAS=BULLISH, STATE∈trending, THESIS≠FAILED

    2. FULL_BEARISH_ALIGNMENT
       ALL layers present: HTF_BIAS=BEARISH, STATE∈trending, THESIS≠FAILED

    3. COUNTER_REPRICING
       Higher layer (SWING or INTRADAY) has directional bias B
       Lower layer (INTRADAY or SCALP) is repricing AGAINST B
       No HTF protected swing break in higher layer

    4. PARTIAL_ALIGNMENT
       Exactly 2 of 3 layers share the same directional bias

    5. MULTI_LAYER_CONFLICT
       SWING and INTRADAY have OPPOSITE directional biases
       (Opposite biases at the two highest layers = genuine conflict)

    6. NEUTRAL_STACK
       None of the above: mixed signals, compression, no displacement
    ────────────────────────────────────────────────────────

    After classification, apply_health_propagation() may downgrade the result.
    Returns the final (possibly downgraded) AlignmentClassification.
    """
    if not layers:
        logger.warning("classify_alignment called with empty layers dict")
        return AlignmentClassification.NEUTRAL_STACK

    raw = _classify_raw(layers)
    final = apply_health_propagation(raw, layers)

    logger.info(
        f"Alignment: raw={raw.value} → final={final.value} | "
        f"layers={list(layers.keys())}"
    )
    return final


def _classify_raw(layers: Dict[str, LayerOutput]) -> AlignmentClassification:
    """
    Raw classification before health propagation.
    Pure evaluation of bias + state conditions only.

    Priority (strict, first match wins):
      1. FULL_BULLISH or FULL_BEARISH — all three aligned, all trending, none failed
      2. MULTI_LAYER_CONFLICT — SWING and INTRADAY have OPPOSITE directional biases
         (checked before PARTIAL because opposite biases at the top two layers
          is a more severe condition than two-layer agreement)
      3. COUNTER_REPRICING — higher layer intact bias, lower layer repricing
         against it WITHOUT its own opposite structural bias
      4. PARTIAL_ALIGNMENT — exactly 2 of 3 share the same directional bias
      5. NEUTRAL_STACK — everything else
    """
    n = len(layers)

    # ── Rule 1: FULL BULLISH ─────────────────────────────────────────────────
    if (n == 3
            and _layers_all_directional_bias(layers, "BULLISH")
            and _layers_all_trending(layers)
            and _layers_no_failed_thesis(layers)):
        return AlignmentClassification.FULL_BULLISH_ALIGNMENT

    # ── Rule 2: FULL BEARISH ─────────────────────────────────────────────────
    if (n == 3
            and _layers_all_directional_bias(layers, "BEARISH")
            and _layers_all_trending(layers)
            and _layers_no_failed_thesis(layers)):
        return AlignmentClassification.FULL_BEARISH_ALIGNMENT

    # ── Rule 3: COUNTER_REPRICING (evaluated BEFORE MULTI_LAYER_CONFLICT) ────
    # When a lower layer is in a REPRICING state (engine explicitly flagged
    # is_repricing=True and state=REPRICING), this is a contained counter-move
    # within the higher layer's intact bias — not a structural break.
    #
    # This must be evaluated BEFORE MULTI_LAYER_CONFLICT because:
    # During repricing, the lower layer's HTFBias may flip temporarily
    # (e.g. 4H structure temporarily shows BULLISH internal structure
    #  while the 1D remains BEARISH). The engine marks is_repricing=True
    # to signal this is not a genuine bias reversal.
    #
    # Strict gate: only fires when lower layer has is_repricing=True AND
    # state=REPRICING. Any other structural state (INTERNAL_SHIFT, etc.)
    # with an opposite bias falls through to MULTI_LAYER_CONFLICT.
    counter_result = _check_counter_repricing(layers)
    if counter_result:
        return AlignmentClassification.COUNTER_REPRICING

    # ── Rule 4: MULTI_LAYER_CONFLICT ─────────────────────────────────────────
    # Opposite HTF biases across layers that are NOT in a repricing state.
    # SWING and INTRADAY are the highest pair — conflict there is most severe.
    swing = layers.get("SWING")
    intraday = layers.get("INTRADAY")
    if swing and intraday:
        swing_bias = _directional_bias(swing)
        intraday_bias = _directional_bias(intraday)
        if (swing_bias and intraday_bias
                and swing_bias != intraday_bias):
            return AlignmentClassification.MULTI_LAYER_CONFLICT

    # Also catch opposing biases at any other layer pair
    if _has_opposite_biases(layers):
        return AlignmentClassification.MULTI_LAYER_CONFLICT

    # ── Rule 5: PARTIAL_ALIGNMENT ─────────────────────────────────────────────
    # 2 or more layers share the same directional bias, but conditions
    # prevent FULL alignment (e.g. one layer in RANGE or FAILED).
    # "Partial" means majority (not unanimous valid confluence).
    bull_count = _count_directional_bias(layers, "BULLISH")
    bear_count = _count_directional_bias(layers, "BEARISH")
    if bull_count >= 2 or bear_count >= 2:
        return AlignmentClassification.PARTIAL_ALIGNMENT

    # ── Rule 6: NEUTRAL_STACK ────────────────────────────────────────────────
    return AlignmentClassification.NEUTRAL_STACK


def _check_counter_repricing(layers: Dict[str, LayerOutput]) -> bool:
    """
    COUNTER_REPRICING: higher layer has directional bias and intact structure;
    lower layer is explicitly in REPRICING state (state=REPRICING AND
    is_repricing=True, as flagged by the engine).

    The `is_repricing=True` flag is set by ICTEngine when the LTF displacement
    is against the HTF bias but WITHOUT an HTF protected swing break. This is
    the engine's explicit determination that the move is a contained counter-move,
    not a structural reversal.

    When `is_repricing=True`, the lower layer's HTFBias may appear to flip
    temporarily (e.g. 4H internal structure looks BULLISH during a BEARISH
    SWING retracement). This is expected and does NOT indicate MULTI_LAYER_CONFLICT.
    The `is_repricing` flag is the truth signal — not the transient HTFBias.

    Strict gate (all conditions must be met):
      1. Higher layer: has established directional bias
      2. Lower layer: state == REPRICING (not INTERNAL_SHIFT, REVERSAL_PENDING, etc.)
      3. Lower layer: is_repricing == True (engine explicitly classified it)
      4. Higher layer: structure intact (structure_alignment ≠ COUNTER_REPRICING)

    Scenario 3 (INTERNAL_SHIFT + opposite bias) correctly falls through to
    MULTI_LAYER_CONFLICT because is_repricing=False.
    """
    pairs_to_check = [
        ("SWING", "INTRADAY"),
        ("SWING", "SCALP"),
        ("INTRADAY", "SCALP"),
    ]

    for higher_name, lower_name in pairs_to_check:
        higher = layers.get(higher_name)
        lower = layers.get(lower_name)
        if not higher or not lower:
            continue

        higher_bias = _directional_bias(higher)
        if not higher_bias:
            continue

        # Strict gate: lower layer must be in REPRICING state AND
        # engine must have explicitly set is_repricing=True
        if lower.state != MarketState.REPRICING or not lower.is_repricing:
            continue

        # Higher layer's structure must be intact (no opposing HTF break confirmed)
        higher_structure_intact = (
            higher.engine_output.structure_alignment != StructureAlignment.COUNTER_REPRICING
        )

        if higher_structure_intact:
            logger.debug(
                f"COUNTER_REPRICING: {higher_name}({higher_bias}) "
                f"+ {lower_name}(state=REPRICING, is_repricing=True)"
            )
            return True

    return False


# ─────────────────────────────────────────────────────────────────────────────
# PHASE 3 — STACK CONFIDENCE (weighted average + alignment multiplier)
# ─────────────────────────────────────────────────────────────────────────────

def compute_stack_confidence(
    layers: Dict[str, LayerOutput],
    alignment: AlignmentClassification,
) -> float:
    """
    Phase 3: Compute stack-level confidence score.

    Algorithm:
      1. Weighted average of layer confidences (SWING=0.5, INTRADAY=0.3, SCALP=0.2)
         If a layer is missing, redistribute its weight proportionally.
      2. Apply alignment multiplier (from ALIGNMENT_MULTIPLIERS dict).
      3. Apply FAILED_THESIS_CONFIDENCE_PENALTY for each layer with FAILED thesis.
      4. Clamp result to [0.0, 100.0].

    No randomness. No time dependency. Same inputs → same output always.
    """
    if not layers:
        return 0.0

    # ── Step 1: Weighted average with weight redistribution for missing layers ─
    available_weight = sum(
        LAYER_WEIGHTS[name] for name in layers if name in LAYER_WEIGHTS
    )

    if available_weight == 0:
        return 0.0

    weighted_sum = sum(
        layer.confidence * LAYER_WEIGHTS[name]
        for name, layer in layers.items()
        if name in LAYER_WEIGHTS
    )

    # Normalise to available weight (handles missing layers)
    base_confidence = weighted_sum / available_weight

    # ── Step 2: Apply alignment multiplier ──────────────────────────────────
    multiplier = ALIGNMENT_MULTIPLIERS.get(alignment, 0.7)
    confidence = base_confidence * multiplier

    # ── Step 3: Apply per-layer FAILED thesis penalty ────────────────────────
    failed_count = sum(
        1 for layer in layers.values()
        if layer.thesis_health == ThesisHealth.FAILED
    )
    if failed_count > 0:
        penalty = failed_count * FAILED_THESIS_CONFIDENCE_PENALTY
        confidence -= penalty
        logger.debug(
            f"Stack confidence: applied FAILED thesis penalty "
            f"×{failed_count} = -{penalty:.1f}pts"
        )

    # ── Step 4: Clamp ────────────────────────────────────────────────────────
    final = max(0.0, min(100.0, confidence))

    logger.debug(
        f"Stack confidence: "
        f"base={base_confidence:.1f} × {multiplier} = {base_confidence * multiplier:.1f} "
        f"→ after_penalties={final:.1f}"
    )

    return round(final, 2)


# ─────────────────────────────────────────────────────────────────────────────
# DOMINANT BIAS RESOLUTION
# ─────────────────────────────────────────────────────────────────────────────

def resolve_dominant_bias(layers: Dict[str, LayerOutput]) -> str:
    """
    Dominant bias is determined by SWING layer (per spec).
    Falls back to INTRADAY if SWING is missing.
    Falls back to SCALP if both missing.
    Returns 'BULLISH', 'BEARISH', or 'TRANSITIONAL'.
    """
    for preferred in ("SWING", "INTRADAY", "SCALP"):
        layer = layers.get(preferred)
        if layer:
            return layer.htf_bias.value
    return "TRANSITIONAL"


def resolve_conflict_flag(alignment: AlignmentClassification) -> bool:
    """
    Conflict flag is True when alignment indicates structural disagreement.
    """
    return alignment in (
        AlignmentClassification.MULTI_LAYER_CONFLICT,
        AlignmentClassification.COUNTER_REPRICING,
    )
