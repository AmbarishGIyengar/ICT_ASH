"""
ICT Engine — Confidence Scoring Model  [v2 — Institutional Upgrade]

v2 Weight Distribution (must sum = 1.0):
  HTF Alignment          = 0.20
  Liquidity Clarity      = 0.10  (base; modulated by LiquidityTier multiplier)
  Displacement Strength  = 0.15
  Acceptance             = 0.10
  Premium/Discount       = 0.10  (uses DealingRange, not PDArray)
  Volatility Regime      = 0.05  (v2 regime: TRENDING|COMPRESSED|EXPANDING)
  Liquidity Tier Weight  = 0.10  (NEW — external/internal hierarchy)
  OB Quality Score       = 0.10  (NEW — order block validity gate)
  Structure Alignment    = 0.10  (NEW — HTF/LTF conflict resolution)
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional

from core.models import (
    HTFBias, SweepType, LiquidityTier, DisplacementEvent,
    AcceptanceResult, DealingRange, PDArray, VolatilityRegime,
    VolatilityRegimeV2, SignalDirection, MarketState, RiskRegime,
    StructureAlignment,
)
from core.technicals import (
    volatility_regime_score, clamp,
    volatility_regime_v2_score, structure_alignment_score,
)

# ─────────────────────────────────────────────
# SCORE WEIGHTS v2
# ─────────────────────────────────────────────

W_HTF_ALIGNMENT       = 0.20
W_LIQUIDITY_BASE      = 0.10
W_DISPLACEMENT        = 0.15
W_ACCEPTANCE          = 0.10
W_PREMIUM_DISCOUNT    = 0.10
W_VOLATILITY_REGIME   = 0.05
W_LIQUIDITY_TIER      = 0.10
W_OB_QUALITY          = 0.10
W_STRUCTURE_ALIGNMENT = 0.10

_WEIGHT_SUM = (
    W_HTF_ALIGNMENT + W_LIQUIDITY_BASE + W_DISPLACEMENT + W_ACCEPTANCE
    + W_PREMIUM_DISCOUNT + W_VOLATILITY_REGIME + W_LIQUIDITY_TIER
    + W_OB_QUALITY + W_STRUCTURE_ALIGNMENT
)
assert abs(_WEIGHT_SUM - 1.0) < 1e-9, f"Weights must sum to 1.0, got {_WEIGHT_SUM}"


# ─────────────────────────────────────────────
# INDIVIDUAL SCORE FUNCTIONS
# ─────────────────────────────────────────────

def htf_alignment_score(htf_bias: HTFBias, signal: SignalDirection) -> float:
    if htf_bias == HTFBias.TRANSITIONAL:
        return 40.0
    if htf_bias == HTFBias.BULLISH and signal == SignalDirection.LONG:
        return 100.0
    if htf_bias == HTFBias.BEARISH and signal == SignalDirection.SHORT:
        return 100.0
    return 40.0


def liquidity_base_score(sweep_type: SweepType) -> float:
    return {SweepType.EXTERNAL: 100.0, SweepType.INTERNAL: 60.0, SweepType.NONE: 20.0}[sweep_type]


def liquidity_tier_component_score(tier: LiquidityTier) -> float:
    """Standalone tier component — enforces external > internal hierarchy."""
    return tier.base_score


def weighted_liquidity_score(sweep_type: SweepType, tier: LiquidityTier) -> float:
    """Base score × tier multiplier. External always dominates internal."""
    base = liquidity_base_score(sweep_type)
    return clamp(base * tier.weight_multiplier)


def displacement_score_v2(displacement: DisplacementEvent) -> float:
    if not displacement.valid:
        return 0.0
    return clamp(displacement.strength)


def acceptance_score_v2(acceptance: AcceptanceResult) -> float:
    return acceptance.score


def pd_confluence_score(
    dealing_range: Optional[DealingRange],
    pd_array: Optional[PDArray],
    current_price: float,
    htf_bias: HTFBias,
) -> float:
    """DealingRange (HTF swing-to-swing) takes priority over legacy PDArray."""
    if dealing_range is not None:
        return dealing_range.pd_score(current_price, htf_bias)
    if pd_array is not None:
        return pd_array.pd_score(current_price, htf_bias)
    return 50.0


def volatility_regime_score_v2(
    regime_v2: VolatilityRegimeV2,
    displacement_valid: bool,
    signal: SignalDirection,
    state: MarketState,
) -> float:
    is_trend = state in (MarketState.TREND_CONTINUATION, MarketState.CONFIRMED_REVERSAL)
    return volatility_regime_v2_score(regime_v2, displacement_valid, is_trend)


def ob_quality_component_score(ob_quality: float, ob_threshold: float = 65.0) -> float:
    """Returns ob_quality score only if >= threshold. Else 0 (OB gate)."""
    if ob_quality >= ob_threshold:
        return clamp(ob_quality)
    return 0.0


def _alignment_score(alignment: StructureAlignment) -> float:
    return structure_alignment_score(alignment)


# ─────────────────────────────────────────────
# COMPOSITE CONFIDENCE BREAKDOWN
# ─────────────────────────────────────────────

@dataclass
class ConfidenceBreakdown:
    htf_score: float
    liquidity_score: float
    displacement_score: float
    acceptance_score: float
    pd_score: float
    regime_score: float
    liquidity_tier_score: float
    ob_quality_score: float
    structure_alignment_score: float
    final_confidence: float

    def to_dict(self) -> dict:
        return {
            "htf_alignment": round(self.htf_score, 2),
            "liquidity_base": round(self.liquidity_score, 2),
            "displacement": round(self.displacement_score, 2),
            "acceptance": round(self.acceptance_score, 2),
            "premium_discount": round(self.pd_score, 2),
            "volatility_regime": round(self.regime_score, 2),
            "liquidity_tier": round(self.liquidity_tier_score, 2),
            "ob_quality": round(self.ob_quality_score, 2),
            "structure_alignment": round(self.structure_alignment_score, 2),
            "final": round(self.final_confidence, 2),
        }


# ─────────────────────────────────────────────
# MAIN CONFIDENCE FUNCTION  (v2)
# ─────────────────────────────────────────────

def compute_confidence(
    htf_bias: HTFBias,
    signal: SignalDirection,
    sweep_type: SweepType,
    displacement: DisplacementEvent,
    acceptance: AcceptanceResult,
    pd_array: Optional[PDArray],
    current_price: float,
    volatility_regime: VolatilityRegime,       # kept for backcompat
    state: MarketState,
    liquidity_tier: LiquidityTier = LiquidityTier.NONE,
    ob_quality: float = 0.0,
    structure_alignment: StructureAlignment = StructureAlignment.TRANSITIONAL,
    volatility_regime_v2: VolatilityRegimeV2 = VolatilityRegimeV2.TRENDING,
    dealing_range: Optional[DealingRange] = None,
) -> ConfidenceBreakdown:
    s_htf   = htf_alignment_score(htf_bias, signal)
    s_liq   = weighted_liquidity_score(sweep_type, liquidity_tier)
    s_disp  = displacement_score_v2(displacement)
    s_acc   = acceptance_score_v2(acceptance)
    s_pd    = pd_confluence_score(dealing_range, pd_array, current_price, htf_bias)
    s_reg   = volatility_regime_score_v2(volatility_regime_v2, displacement.valid, signal, state)
    s_tier  = liquidity_tier_component_score(liquidity_tier)
    s_ob    = ob_quality_component_score(ob_quality)
    s_align = _alignment_score(structure_alignment)

    final = (
        W_HTF_ALIGNMENT       * s_htf
        + W_LIQUIDITY_BASE    * s_liq
        + W_DISPLACEMENT      * s_disp
        + W_ACCEPTANCE        * s_acc
        + W_PREMIUM_DISCOUNT  * s_pd
        + W_VOLATILITY_REGIME * s_reg
        + W_LIQUIDITY_TIER    * s_tier
        + W_OB_QUALITY        * s_ob
        + W_STRUCTURE_ALIGNMENT * s_align
    )

    return ConfidenceBreakdown(
        htf_score=s_htf,
        liquidity_score=s_liq,
        displacement_score=s_disp,
        acceptance_score=s_acc,
        pd_score=s_pd,
        regime_score=s_reg,
        liquidity_tier_score=s_tier,
        ob_quality_score=s_ob,
        structure_alignment_score=s_align,
        final_confidence=clamp(final),
    )


# ─────────────────────────────────────────────
# RISK REGIME CLASSIFICATION
# ─────────────────────────────────────────────

def classify_risk_regime(
    htf_bias: HTFBias,
    signal: SignalDirection,
    state: MarketState,
    confidence: float,
) -> RiskRegime:
    if confidence < 30:
        return RiskRegime.AVOID
    aligned = (
        (htf_bias == HTFBias.BULLISH and signal == SignalDirection.LONG)
        or (htf_bias == HTFBias.BEARISH and signal == SignalDirection.SHORT)
    )
    if state in (MarketState.TREND_CONTINUATION, MarketState.CONFIRMED_REVERSAL) and aligned:
        return RiskRegime.TREND
    elif state == MarketState.RANGE:
        return RiskRegime.RANGE
    elif state in (MarketState.REPRICING, MarketState.INTERNAL_SHIFT):
        return RiskRegime.COUNTER_TREND
    return RiskRegime.AVOID
