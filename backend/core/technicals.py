"""
ICT Engine — Technical Utilities  [v2]
ATR, volatility regime, range compression detection, normalization helpers.
All computations are deterministic and purely mathematical.

v2 additions:
  - detect_compression(): ATR contraction + body shrinkage + range tightening
  - classify_volatility_regime_v2(): TRENDING | COMPRESSED | EXPANDING
  - structure_alignment_score(): HTF/LTF conflict scoring
"""
from __future__ import annotations
from typing import List, Optional, Tuple
import math

from core.models import Candle, VolatilityRegime, VolatilityRegimeV2, StructureAlignment


# ─────────────────────────────────────────────
# ATR (Wilder's Smoothed)
# ─────────────────────────────────────────────

def true_range(candle: Candle, prev_close: Optional[float] = None) -> float:
    """
    TR = max(H-L, |H-C_prev|, |L-C_prev|)
    If no prev_close, TR = H - L.
    """
    hl = candle.high - candle.low
    if prev_close is None:
        return hl
    hc = abs(candle.high - prev_close)
    lc = abs(candle.low - prev_close)
    return max(hl, hc, lc)


def compute_atr(candles: List[Candle], period: int = 14) -> List[float]:
    """
    Returns ATR array aligned with candles list.
    Index 0..(period-2) = NaN-equivalent (0.0).
    Uses Wilder's smoothing: ATR[t] = (ATR[t-1] * (n-1) + TR[t]) / n
    """
    n = len(candles)
    if n == 0:
        return []

    tr_values: List[float] = []
    for i, c in enumerate(candles):
        prev = candles[i - 1].close if i > 0 else None
        tr_values.append(true_range(c, prev))

    atr_values: List[float] = [0.0] * n

    if n < period:
        # Not enough data — use simple mean of available TRs
        mean_tr = sum(tr_values) / n if n > 0 else 0.0
        for i in range(n):
            atr_values[i] = mean_tr
        return atr_values

    # Seed: simple average of first `period` TRs
    seed = sum(tr_values[:period]) / period
    atr_values[period - 1] = seed

    for i in range(period, n):
        atr_values[i] = (atr_values[i - 1] * (period - 1) + tr_values[i]) / period

    # Fill early values with seed
    for i in range(period - 1):
        atr_values[i] = seed

    return atr_values


# ─────────────────────────────────────────────
# VOLATILITY REGIME CLASSIFICATION
# ─────────────────────────────────────────────

def classify_volatility_regime(
    atr_values: List[float],
    lookback: int = 50,
) -> VolatilityRegime:
    """
    Compare current ATR to rolling average over `lookback` bars.
    ratio = current_atr / avg_atr
    """
    if not atr_values:
        return VolatilityRegime.NORMAL

    current_atr = atr_values[-1]
    window = atr_values[-lookback:] if len(atr_values) >= lookback else atr_values
    avg_atr = sum(window) / len(window) if window else current_atr

    if avg_atr == 0:
        return VolatilityRegime.NORMAL

    ratio = current_atr / avg_atr

    if ratio < 0.6:
        return VolatilityRegime.LOW
    elif ratio < 1.4:
        return VolatilityRegime.NORMAL
    elif ratio < 2.0:
        return VolatilityRegime.HIGH
    else:
        return VolatilityRegime.EXTREME


def volatility_regime_score(regime: VolatilityRegime, signal_is_trend: bool) -> float:
    """
    Score 0–100: trend signals prefer NORMAL/HIGH, avoid EXTREME/LOW.
    Counter-trend signals prefer LOW volatility.
    """
    if signal_is_trend:
        return {
            VolatilityRegime.LOW: 30.0,
            VolatilityRegime.NORMAL: 80.0,
            VolatilityRegime.HIGH: 90.0,
            VolatilityRegime.EXTREME: 40.0,
        }[regime]
    else:
        return {
            VolatilityRegime.LOW: 80.0,
            VolatilityRegime.NORMAL: 60.0,
            VolatilityRegime.HIGH: 30.0,
            VolatilityRegime.EXTREME: 10.0,
        }[regime]


# ─────────────────────────────────────────────
# NORMALIZATION HELPERS
# ─────────────────────────────────────────────

def normalize_to_100(value: float, min_val: float, max_val: float) -> float:
    """Linear normalization clamped to [0, 100]."""
    if max_val == min_val:
        return 50.0
    normalized = (value - min_val) / (max_val - min_val) * 100.0
    return max(0.0, min(100.0, normalized))


def clamp(value: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return max(lo, min(hi, value))


# ─────────────────────────────────────────────
# DISPLACEMENT STRENGTH NORMALIZATION
# ─────────────────────────────────────────────
# raw_ratio = abs(close - open) / ATR
# Normalize: assume ratio 0 → score 0, ratio 2.0+ → score 100

DISPLACEMENT_NORM_MAX = 2.0


def displacement_strength_score(raw_ratio: float) -> float:
    return clamp(raw_ratio / DISPLACEMENT_NORM_MAX * 100.0)


# ─────────────────────────────────────────────
# RANGE COMPRESSION DETECTION  (v2 — Upgrade 4)
# ─────────────────────────────────────────────

def _atr_percentile(atr_values: List[float], window: int = 50) -> float:
    """
    Returns the 20th percentile of the ATR window.
    ATR below this level indicates compression.
    """
    if not atr_values:
        return 0.0
    w = atr_values[-window:] if len(atr_values) >= window else atr_values
    sorted_w = sorted(w)
    idx = max(0, int(len(sorted_w) * 0.20) - 1)
    return sorted_w[idx]


def _body_shrinkage(candles: List[Candle], n: int = 8) -> float:
    """
    Returns ratio of avg body in last n//2 bars vs prior n//2 bars.
    < 0.75 indicates shrinkage (compression signal).
    """
    if len(candles) < n:
        return 1.0
    half = n // 2
    recent = [c.body for c in candles[-half:]]
    prior = [c.body for c in candles[-(n):-(half)]]
    avg_recent = sum(recent) / max(len(recent), 1)
    avg_prior = sum(prior) / max(len(prior), 1)
    if avg_prior == 0:
        return 1.0
    return avg_recent / avg_prior


def _range_tightening(candles: List[Candle], n: int = 8) -> float:
    """
    Returns ratio of avg (high-low) in last n//2 bars vs prior n//2 bars.
    < 0.75 indicates tightening.
    """
    if len(candles) < n:
        return 1.0
    half = n // 2
    recent = [c.range for c in candles[-half:]]
    prior = [c.range for c in candles[-(n):-(half)]]
    avg_recent = sum(recent) / max(len(recent), 1)
    avg_prior = sum(prior) / max(len(prior), 1)
    if avg_prior == 0:
        return 1.0
    return avg_recent / avg_prior


class CompressionResult:
    """
    Compression diagnostics. All three signals must be checked.
    compression_score: 0–3 (how many compression criteria are met).
    """
    __slots__ = (
        "atr_compressed", "body_shrinking", "range_tightening",
        "compression_score", "atr_percentile_threshold",
        "current_atr", "body_ratio", "range_ratio",
    )

    def __init__(
        self,
        atr_compressed: bool,
        body_shrinking: bool,
        range_tightening: bool,
        atr_percentile_threshold: float,
        current_atr: float,
        body_ratio: float,
        range_ratio: float,
    ):
        self.atr_compressed = atr_compressed
        self.body_shrinking = body_shrinking
        self.range_tightening = range_tightening
        self.compression_score = sum([atr_compressed, body_shrinking, range_tightening])
        self.atr_percentile_threshold = atr_percentile_threshold
        self.current_atr = current_atr
        self.body_ratio = body_ratio
        self.range_ratio = range_ratio

    @property
    def is_compressed(self) -> bool:
        """True if at least 2 of 3 compression criteria met."""
        return self.compression_score >= 2

    def to_dict(self) -> dict:
        return {
            "is_compressed": self.is_compressed,
            "compression_score": self.compression_score,
            "atr_compressed": self.atr_compressed,
            "body_shrinking": self.body_shrinking,
            "range_tightening": self.range_tightening,
            "current_atr": round(self.current_atr, 4),
            "atr_threshold": round(self.atr_percentile_threshold, 4),
            "body_ratio": round(self.body_ratio, 3),
            "range_ratio": round(self.range_ratio, 3),
        }


def detect_compression(
    candles: List[Candle],
    atr_values: List[float],
    atr_lookback: int = 50,
    body_lookback: int = 8,
    body_threshold: float = 0.75,
    range_threshold: float = 0.75,
) -> CompressionResult:
    """
    Compression is defined by ALL of the following being detectable:
      1. ATR below rolling 20th percentile (contracting volatility)
      2. Candle body size shrinking over last N bars (< threshold ratio)
      3. High/Low range tightening over last N bars (< threshold ratio)

    Returns CompressionResult. is_compressed = True if ≥ 2 of 3 criteria met.

    Compression influences confidence:
      - Boosts breakout/displacement signal confidence when price breaks out of compression
      - Reduces mean-reversion signal strength during compression
    """
    current_atr = atr_values[-1] if atr_values else 0.0
    percentile_20 = _atr_percentile(atr_values, window=atr_lookback)

    atr_compressed = current_atr < percentile_20 and percentile_20 > 0
    body_ratio = _body_shrinkage(candles, n=body_lookback)
    body_shrinking = body_ratio < body_threshold
    range_ratio = _range_tightening(candles, n=body_lookback)
    range_tight = range_ratio < range_threshold

    return CompressionResult(
        atr_compressed=atr_compressed,
        body_shrinking=body_shrinking,
        range_tightening=range_tight,
        atr_percentile_threshold=percentile_20,
        current_atr=current_atr,
        body_ratio=body_ratio,
        range_ratio=range_ratio,
    )


# ─────────────────────────────────────────────
# VOLATILITY REGIME V2  (TRENDING | COMPRESSED | EXPANDING)
# ─────────────────────────────────────────────

def classify_volatility_regime_v2(
    atr_values: List[float],
    candles: List[Candle],
    lookback: int = 50,
) -> VolatilityRegimeV2:
    """
    Three-state regime classification:
      COMPRESSED: ATR contracting + body/range shrinkage (≥2 compression criteria met)
      EXPANDING:  ATR significantly above 20th percentile AND increasing
                  (prior bar ATR was in compressed zone OR ATR expanding fast)
      TRENDING:   Default when not compressed or expanding
    """
    if len(atr_values) < 3:
        return VolatilityRegimeV2.TRENDING

    compression = detect_compression(candles, atr_values, atr_lookback=lookback)

    if compression.is_compressed:
        return VolatilityRegimeV2.COMPRESSED

    # Check for expansion: current ATR > 1.5× the 20th percentile AND
    # current ATR > prior ATR (ATR is increasing)
    current_atr = atr_values[-1]
    prior_atr = atr_values[-2]
    percentile_20 = compression.atr_percentile_threshold

    if (
        percentile_20 > 0
        and current_atr > 1.5 * percentile_20
        and current_atr > prior_atr
    ):
        return VolatilityRegimeV2.EXPANDING

    return VolatilityRegimeV2.TRENDING


def volatility_regime_v2_score(
    regime: VolatilityRegimeV2,
    displacement_valid: bool,
    signal_is_trend: bool,
) -> float:
    """
    Score 0–100 for v2 regime:
      COMPRESSED + displacement → 90 (breakout setup, high confidence)
      COMPRESSED + no displacement → 30 (avoid mean-reversion)
      EXPANDING → 85 (trend confirmation)
      TRENDING → 70 (normal)
    """
    if regime == VolatilityRegimeV2.COMPRESSED:
        return 90.0 if displacement_valid else 30.0
    elif regime == VolatilityRegimeV2.EXPANDING:
        return 85.0 if signal_is_trend else 50.0
    else:  # TRENDING
        return 70.0


# ─────────────────────────────────────────────
# STRUCTURE ALIGNMENT SCORE  (v2 — Upgrade 5)
# ─────────────────────────────────────────────

def structure_alignment_score(alignment: StructureAlignment) -> float:
    """
    Score 0–100 for HTF/LTF alignment state.
    ALIGNED → boost confidence
    COUNTER_REPRICING → reduce confidence (not reversal — just repricing)
    TRANSITIONAL → neutral
    """
    return {
        StructureAlignment.ALIGNED: 100.0,
        StructureAlignment.TRANSITIONAL: 50.0,
        StructureAlignment.COUNTER_REPRICING: 20.0,
    }[alignment]
