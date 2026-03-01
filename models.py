from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, List, Tuple


# ============================================================
# ENUMS
# ============================================================

class HTFBias(str, Enum):
    BULLISH = "BULLISH"
    BEARISH = "BEARISH"
    TRANSITIONAL = "TRANSITIONAL"


class DisplacementDirection(str, Enum):
    UP = "UP"
    DOWN = "DOWN"
    NONE = "NONE"


class MarketState(str, Enum):
    TREND_CONTINUATION = "TREND_CONTINUATION"
    REPRICING = "REPRICING"
    INTERNAL_SHIFT = "INTERNAL_SHIFT"
    REVERSAL_PENDING = "REVERSAL_PENDING"
    CONFIRMED_REVERSAL = "CONFIRMED_REVERSAL"
    RANGE = "RANGE"


class SignalDirection(str, Enum):
    LONG = "LONG"
    SHORT = "SHORT"
    FLAT = "FLAT"


class SweepType(str, Enum):
    EXTERNAL = "EXTERNAL"
    INTERNAL = "INTERNAL"
    NONE = "NONE"


class RiskRegime(str, Enum):
    TREND = "TREND"
    COUNTER_TREND = "COUNTER_TREND"
    RANGE = "RANGE"
    AVOID = "AVOID"


class LiquidityTier(str, Enum):
    EXTERNAL = "EXTERNAL"
    INTERNAL = "INTERNAL"
    NONE = "NONE"

    @property
    def base_score(self) -> float:
        scores = {"EXTERNAL": 100.0, "INTERNAL": 60.0, "NONE": 20.0}
        return scores[self.value]

    @property
    def weight_multiplier(self) -> float:
        multipliers = {"EXTERNAL": 1.0, "INTERNAL": 0.6, "NONE": 0.2}
        return multipliers[self.value]


class StructureAlignment(str, Enum):
    ALIGNED = "ALIGNED"
    COUNTER_REPRICING = "COUNTER_REPRICING"
    TRANSITIONAL = "TRANSITIONAL"


class VolatilityRegime(str, Enum):
    """Legacy v1 volatility regime (ratio-based). Used by state_machine and backcompat."""
    LOW = "LOW"
    NORMAL = "NORMAL"
    HIGH = "HIGH"
    EXTREME = "EXTREME"


class VolatilityRegimeV2(str, Enum):
    TRENDING = "TRENDING"
    COMPRESSED = "COMPRESSED"
    EXPANDING = "EXPANDING"


class PDPosition(str, Enum):
    PREMIUM = "PREMIUM"
    DISCOUNT = "DISCOUNT"
    EQUILIBRIUM = "EQUILIBRIUM"


class Timeframe(str, Enum):
    M1 = "1m"
    M5 = "5m"
    M15 = "15m"
    M30 = "30m"
    H1 = "1h"
    H4 = "4h"
    D1 = "1d"
    W1 = "1w"


# ============================================================
# BASIC DATA MODELS
# ============================================================

@dataclass
class Candle:
    timestamp: int          # Unix epoch ms
    open: float
    high: float
    low: float
    close: float
    volume: float
    timeframe: Timeframe = Timeframe.M15

    @property
    def body(self) -> float:
        return abs(self.close - self.open)

    @property
    def range(self) -> float:
        return self.high - self.low

    @property
    def is_bullish(self) -> bool:
        return self.close > self.open

    @property
    def is_bearish(self) -> bool:
        return self.close < self.open

    @property
    def midpoint(self) -> float:
        return (self.high + self.low) / 2.0


@dataclass
class SwingPoint:
    """Confirmed swing high or low from HTF/LTF candle sequence."""
    index: int
    price: float
    timestamp: int
    is_high: bool
    confirmed: bool
    protected: bool = False


@dataclass
class StructureContext:
    """Current and previous confirmed swing highs/lows + last displacement direction."""
    last_displacement_direction: DisplacementDirection = DisplacementDirection.NONE
    sh_current: Optional[SwingPoint] = None
    sh_previous: Optional[SwingPoint] = None
    sl_current: Optional[SwingPoint] = None
    sl_previous: Optional[SwingPoint] = None


@dataclass
class LiquidityLevel:
    """
    A price level representing liquidity (external swing or internal equal h/l).
    Mutable: swept and swept_at are set when price takes the level.
    """
    price: float
    level_type: str          # "swing_high_external", "swing_low_external", etc.
    sweep_type: SweepType
    formed_at: int           # timestamp
    swept: bool = False
    swept_at: Optional[int] = None

    @property
    def liquidity_score(self) -> float:
        """Priority score: EXTERNAL > INTERNAL."""
        return 100.0 if self.sweep_type == SweepType.EXTERNAL else 60.0


@dataclass
class DisplacementEvent:
    """Result of displacement detection on a single candle."""
    candle_index: int
    direction: DisplacementDirection
    strength: float          # Normalised 0–100
    raw_ratio: float         # abs(close-open) / ATR
    atr_at_event: float
    timestamp: int
    valid: bool


@dataclass
class AcceptanceResult:
    """Result of acceptance check (N closes beyond key level)."""
    level: float
    direction: DisplacementDirection
    closes_beyond: int
    required: int
    confirmed: bool

    @property
    def score(self) -> float:
        """Confidence contribution: 0 if not confirmed, proportional if confirmed."""
        if not self.confirmed:
            return 0.0
        return min(100.0, (self.closes_beyond / max(self.required, 1)) * 100.0)


@dataclass
class OrderBlock:
    """
    Order Block: last opposing candle before a significant displacement.
    Mutable: quality_score, htf_aligned, mitigated set post-construction.
    """
    index: int
    open: float
    high: float
    low: float
    close: float
    timestamp: int
    direction: str           # "BEARISH_OB" | "BULLISH_OB"
    caused_bos: bool = False
    caused_mss: bool = False
    mitigated: bool = False
    mitigation_timestamp: Optional[int] = None
    quality_score: float = 0.0
    htf_aligned: bool = False

    @property
    def is_valid(self) -> bool:
        return self.quality_score >= 65.0

    @property
    def midpoint(self) -> float:
        return (self.high + self.low) / 2.0


# Premium/Discount legacy structure used in PD scoring
@dataclass
class PDArray:
    swing_high: float
    swing_low: float

    @property
    def range(self) -> float:
        return self.swing_high - self.swing_low

    @property
    def equilibrium(self) -> float:
        return (self.swing_high + self.swing_low) / 2.0

    @property
    def premium_zone(self) -> Tuple[float, float]:
        return (self.equilibrium, self.swing_high)

    @property
    def discount_zone(self) -> Tuple[float, float]:
        return (self.swing_low, self.equilibrium)

    def classify_price(self, price: float) -> str:
        if price > self.equilibrium:
            return "PREMIUM"
        elif price < self.equilibrium:
            return "DISCOUNT"
        return "EQUILIBRIUM"

    def pd_score(self, price: float, bias: HTFBias) -> float:
        classification = self.classify_price(price)
        if bias == HTFBias.BEARISH and classification == "PREMIUM":
            return 100.0
        elif bias == HTFBias.BULLISH and classification == "DISCOUNT":
            return 100.0
        elif classification == "EQUILIBRIUM":
            return 50.0
        return 20.0


# DealingRange replaces PDArray in the v2 engine; stores actual HTF swing high/low
@dataclass
class DealingRange:
    high: float
    low: float
    formed_at: int              # timestamp when range was formed

    @property
    def equilibrium(self) -> float:
        return (self.high + self.low) / 2.0

    def classify_price(self, price: float) -> str:
        if price > self.equilibrium:
            return "PREMIUM"
        elif price < self.equilibrium:
            return "DISCOUNT"
        return "EQUILIBRIUM"

    def pd_score(self, price: float, bias: HTFBias) -> float:
        classification = self.classify_price(price)
        if bias == HTFBias.BEARISH and classification == "PREMIUM":
            return 100.0
        elif bias == HTFBias.BULLISH and classification == "DISCOUNT":
            return 100.0
        elif classification == "EQUILIBRIUM":
            return 50.0
        return 20.0


@dataclass
class StateTransition:
    from_state: MarketState
    to_state: MarketState
    timestamp: int
    reason: str
    candle_index: int


@dataclass
class ReversalSequenceState:
    external_swept: bool = False
    displacement_confirmed: bool = False
    acceptance_confirmed: bool = False
    structural_confirmed: bool = False
    last_updated: Optional[int] = None

    @property
    def sequence_complete(self) -> bool:
        return (
            self.external_swept
            and self.displacement_confirmed
            and self.acceptance_confirmed
            and self.structural_confirmed
        )

    @property
    def steps_completed(self) -> int:
        return sum([
            self.external_swept,
            self.displacement_confirmed,
            self.acceptance_confirmed,
            self.structural_confirmed,
        ])

    def reset(self) -> None:
        self.external_swept = False
        self.displacement_confirmed = False
        self.acceptance_confirmed = False
        self.structural_confirmed = False
        self.last_updated = None

    def to_dict(self) -> dict:
        return {
            "external_swept": self.external_swept,
            "displacement_confirmed": self.displacement_confirmed,
            "acceptance_confirmed": self.acceptance_confirmed,
            "structural_confirmed": self.structural_confirmed,
            "steps_completed": self.steps_completed,
            "sequence_complete": self.sequence_complete,
        }


# ============================================================
# ENGINE OUTPUT
# ============================================================

@dataclass
class EngineOutput:

    # -------- REQUIRED (NO DEFAULTS FIRST) --------
    symbol: str
    timeframe: Timeframe
    timestamp: int

    htf_bias: HTFBias
    state: MarketState
    sweep: bool
    sweep_type: SweepType
    displacement: bool
    displacement_direction: DisplacementDirection
    repricing: bool

    signal: SignalDirection
    entry_zone: Tuple[float, float]
    stop_loss: float
    target: float
    confidence: float
    risk_regime: RiskRegime

    htf_score: float
    liquidity_score: float
    displacement_score: float
    acceptance_score: float
    pd_score: float
    regime_score: float

    # -------- OPTIONAL (DEFAULTS AFTER REQUIRED) --------
    objective_level: Optional[float] = None
    objective_progress: float = 0.0
    repricing_origin: Optional[float] = None
    repricing_health: float = 1.0
    repricing_weakened: bool = False
    repricing_failed: bool = False

    liquidity_tier: LiquidityTier = LiquidityTier.NONE
    ob_quality_score: float = 0.0
    structure_alignment: StructureAlignment = StructureAlignment.TRANSITIONAL
    volatility_regime_v2: VolatilityRegimeV2 = VolatilityRegimeV2.TRENDING

    dealing_range_high: float = 0.0
    dealing_range_low: float = 0.0
    equilibrium_level: float = 0.0
    pd_position: PDPosition = PDPosition.EQUILIBRIUM

    reversal_sequence: Optional[ReversalSequenceState] = None

    liquidity_tier_score: float = 0.0
    ob_quality_component: float = 0.0
    structure_alignment_score: float = 0.0

    state_history: List[StateTransition] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    # ========================================================

    def to_dict(self) -> dict:
        base = {
            "symbol": self.symbol,
            "timeframe": self.timeframe.value,
            "timestamp": self.timestamp,
            "HTF_BIAS": self.htf_bias.value,
            "STATE": self.state.value,
            "SWEEP": self.sweep,
            "SWEEP_TYPE": self.sweep_type.value,
            "DISPLACEMENT": self.displacement,
            "DISPLACEMENT_DIRECTION": self.displacement_direction.value,
            "REPRICING": self.repricing,
            "SIGNAL": self.signal.value,
            "ENTRY_ZONE": list(self.entry_zone),
            "STOP_LOSS": self.stop_loss,
            "TARGET": self.target,
            "CONFIDENCE": round(self.confidence, 2),
            "RISK_REGIME": self.risk_regime.value,
            "OBJECTIVE_LEVEL": self.objective_level,
            "OBJECTIVE_PROGRESS": round(self.objective_progress, 4),
            "REPRICING_ORIGIN": self.repricing_origin,
            "REPRICING_HEALTH": round(self.repricing_health, 4),
            "REPRICING_WEAKENED": self.repricing_weakened,
            "REPRICING_FAILED": self.repricing_failed,
            "LIQUIDITY_TIER": self.liquidity_tier.value,
            "OB_QUALITY_SCORE": round(self.ob_quality_score, 2),
            "STRUCTURE_ALIGNMENT": self.structure_alignment.value,
            "VOLATILITY_REGIME": self.volatility_regime_v2.value,
            "DEALING_RANGE_HIGH": round(self.dealing_range_high, 2),
            "DEALING_RANGE_LOW": round(self.dealing_range_low, 2),
            "EQUILIBRIUM_LEVEL": round(self.equilibrium_level, 2),
            "PD_POSITION": self.pd_position.value,
            "SCORES": {
                "htf_alignment": round(self.htf_score, 2),
                "liquidity": round(self.liquidity_score, 2),
                "displacement": round(self.displacement_score, 2),
                "acceptance": round(self.acceptance_score, 2),
                "premium_discount": round(self.pd_score, 2),
                "volatility_regime": round(self.regime_score, 2),
                "liquidity_tier": round(self.liquidity_tier_score, 2),
                "ob_quality": round(self.ob_quality_component, 2),
                "structure_alignment": round(self.structure_alignment_score, 2),
            },
            "NOTES": self.notes,
            "STATE_TRANSITIONS": [
                {
                    "from": t.from_state.value,
                    "to": t.to_state.value,
                    "reason": t.reason,
                    "candle_index": t.candle_index,
                    "timestamp": t.timestamp,
                }
                for t in self.state_history
            ],
        }

        if self.reversal_sequence:
            base["REVERSAL_SEQUENCE"] = self.reversal_sequence.to_dict()

        return base
