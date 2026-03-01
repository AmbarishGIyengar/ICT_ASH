"""
ICT Engine — Market State Machine (Part 2)

States:
  TREND_CONTINUATION, REPRICING, INTERNAL_SHIFT,
  REVERSAL_PENDING, CONFIRMED_REVERSAL, RANGE

Valid Transitions (strictly enforced):
  TREND_CONTINUATION → REPRICING         (LTF displacement against HTF, no HTF break)
  REPRICING          → INTERNAL_SHIFT    (LTF BOS, HTF structure intact)
  INTERNAL_SHIFT     → REVERSAL_PENDING  (external liquidity swept)
  REVERSAL_PENDING   → CONFIRMED_REVERSAL (HTF protected swing broken + displacement + acceptance)
  TREND_CONTINUATION → RANGE             (alternating BOS + low volatility)
  ANY                → TREND_CONTINUATION (HTF structure re-confirmed)

FORBIDDEN: TREND_CONTINUATION → CONFIRMED_REVERSAL (must pass through intermediate states)
"""
from __future__ import annotations
from typing import List, Optional, Set, Tuple
import logging
import time

from core.models import (
    MarketState, HTFBias, DisplacementDirection,
    StateTransition, VolatilityRegime,
    SwingPoint, LiquidityLevel, SweepType,
    Candle, StructureAlignment, LiquidityTier,
)

logger = logging.getLogger("ict.state_machine")


# ─────────────────────────────────────────────
# VALID TRANSITION MAP
# ─────────────────────────────────────────────

VALID_TRANSITIONS: dict[MarketState, Set[MarketState]] = {
    MarketState.TREND_CONTINUATION: {
        MarketState.REPRICING,
        MarketState.RANGE,
    },
    MarketState.REPRICING: {
        MarketState.INTERNAL_SHIFT,
        MarketState.TREND_CONTINUATION,   # repricing fails → resumes trend
    },
    MarketState.INTERNAL_SHIFT: {
        MarketState.REVERSAL_PENDING,
        MarketState.TREND_CONTINUATION,   # internal shift invalidated
        MarketState.REPRICING,
    },
    MarketState.REVERSAL_PENDING: {
        MarketState.CONFIRMED_REVERSAL,
        MarketState.TREND_CONTINUATION,   # invalidated
        MarketState.REPRICING,
    },
    MarketState.CONFIRMED_REVERSAL: {
        MarketState.TREND_CONTINUATION,   # reversal becomes new trend
        MarketState.RANGE,
    },
    MarketState.RANGE: {
        MarketState.TREND_CONTINUATION,
        MarketState.REPRICING,
    },
}


# ─────────────────────────────────────────────
# TRANSITION CONDITIONS
# ─────────────────────────────────────────────

class TransitionConditions:
    """Input bundle for state machine evaluation. v2: adds liquidity_tier, alignment, reversal_seq_complete."""
    def __init__(
        self,
        current_state: MarketState,
        htf_bias: HTFBias,
        ltf_displacement_direction: DisplacementDirection,
        ltf_displacement_valid: bool,
        ltf_bos_detected: Optional[str],
        htf_protected_swing_broken: bool,
        external_liquidity_swept: bool,
        acceptance_confirmed: bool,
        volatility_regime: VolatilityRegime,
        alternating_bos_count: int,
        candle_index: int,
        timestamp: int,
        # v2 new fields
        liquidity_tier: "LiquidityTier" = None,
        structure_alignment: "StructureAlignment" = None,
        reversal_sequence_complete: bool = False,
    ):
        self.current_state = current_state
        self.htf_bias = htf_bias
        self.ltf_displacement_direction = ltf_displacement_direction
        self.ltf_displacement_valid = ltf_displacement_valid
        self.ltf_bos_detected = ltf_bos_detected
        self.htf_protected_swing_broken = htf_protected_swing_broken
        self.external_liquidity_swept = external_liquidity_swept
        self.acceptance_confirmed = acceptance_confirmed
        self.volatility_regime = volatility_regime
        self.alternating_bos_count = alternating_bos_count
        self.candle_index = candle_index
        self.timestamp = timestamp
        # v2
        self.liquidity_tier = liquidity_tier
        self.structure_alignment = structure_alignment
        self.reversal_sequence_complete = reversal_sequence_complete


# ─────────────────────────────────────────────
# STATE MACHINE
# ─────────────────────────────────────────────

class MarketStateMachine:
    """
    Deterministic, rule-based state machine.
    All transitions are logged. No probabilistic transitions.
    """

    ALTERNATING_BOS_THRESHOLD = 3       # N alternating BOS → RANGE
    RANGE_LOW_VOL_REGIMES = {VolatilityRegime.LOW, VolatilityRegime.NORMAL}

    def __init__(self, initial_state: MarketState = MarketState.TREND_CONTINUATION):
        self.state: MarketState = initial_state
        self.history: List[StateTransition] = []
        logger.info(f"StateMachine initialized → {self.state.value}")

    def _transition(self, to: MarketState, reason: str, candle_index: int, timestamp: int) -> None:
        if to not in VALID_TRANSITIONS.get(self.state, set()):
            logger.warning(
                f"BLOCKED illegal transition {self.state.value} → {to.value} | {reason}"
            )
            return

        transition = StateTransition(
            from_state=self.state,
            to_state=to,
            timestamp=timestamp,
            reason=reason,
            candle_index=candle_index,
        )
        self.history.append(transition)
        logger.info(
            f"STATE: {self.state.value} → {to.value} | idx={candle_index} | {reason}"
        )
        self.state = to

    def evaluate(self, cond: TransitionConditions) -> MarketState:
        """
        Evaluate one candle's worth of conditions and apply transitions.
        Returns the new (or unchanged) state.
        """
        s = self.state
        bias = cond.htf_bias
        ltf_dir = cond.ltf_displacement_direction

        # ── TREND_CONTINUATION ─────────────────────────────────
        if s == MarketState.TREND_CONTINUATION:

            # Log MTF conflict event when counter-repricing detected
            if (hasattr(cond, 'structure_alignment') and cond.structure_alignment is not None
                    and cond.ltf_displacement_valid):
                from core.models import StructureAlignment
                if cond.structure_alignment == StructureAlignment.COUNTER_REPRICING:
                    logger.info(
                        f"CONFLICT_EVENT @ idx={cond.candle_index}: "
                        f"TREND_CONTINUATION with COUNTER_REPRICING alignment "
                        f"— ltf_disp={cond.ltf_displacement_direction.value} vs HTF={bias.value}"
                    )

            # → REPRICING: LTF displacement opposes HTF bias, no HTF break
            if cond.ltf_displacement_valid and not cond.htf_protected_swing_broken:
                if bias == HTFBias.BULLISH and ltf_dir == DisplacementDirection.DOWN:
                    self._transition(
                        MarketState.REPRICING,
                        "LTF bearish displacement against BULLISH HTF bias, no HTF break",
                        cond.candle_index, cond.timestamp,
                    )
                elif bias == HTFBias.BEARISH and ltf_dir == DisplacementDirection.UP:
                    self._transition(
                        MarketState.REPRICING,
                        "LTF bullish displacement against BEARISH HTF bias, no HTF break",
                        cond.candle_index, cond.timestamp,
                    )

            # → RANGE: alternating BOS + low volatility
            elif (
                cond.alternating_bos_count >= self.ALTERNATING_BOS_THRESHOLD
                and cond.volatility_regime in self.RANGE_LOW_VOL_REGIMES
            ):
                self._transition(
                    MarketState.RANGE,
                    f"Alternating BOS × {cond.alternating_bos_count} + {cond.volatility_regime.value} vol",
                    cond.candle_index, cond.timestamp,
                )

        # ── REPRICING ──────────────────────────────────────────
        elif s == MarketState.REPRICING:

            # → INTERNAL_SHIFT: LTF BOS confirmed, HTF intact
            if cond.ltf_bos_detected and not cond.htf_protected_swing_broken:
                self._transition(
                    MarketState.INTERNAL_SHIFT,
                    f"LTF BOS ({cond.ltf_bos_detected}) while HTF structure intact",
                    cond.candle_index, cond.timestamp,
                )

            # → TREND_CONTINUATION: repricing failed, no BOS, displacement with-trend
            elif cond.ltf_displacement_valid and (
                (bias == HTFBias.BULLISH and ltf_dir == DisplacementDirection.UP) or
                (bias == HTFBias.BEARISH and ltf_dir == DisplacementDirection.DOWN)
            ):
                self._transition(
                    MarketState.TREND_CONTINUATION,
                    "Repricing resolved — with-HTF displacement confirms continuation",
                    cond.candle_index, cond.timestamp,
                )

        # ── INTERNAL_SHIFT ─────────────────────────────────────
        elif s == MarketState.INTERNAL_SHIFT:

            # → REVERSAL_PENDING: external liquidity swept
            if cond.external_liquidity_swept:
                self._transition(
                    MarketState.REVERSAL_PENDING,
                    "External liquidity swept after internal structural shift",
                    cond.candle_index, cond.timestamp,
                )

            # → TREND_CONTINUATION: internal shift invalidated (with-HTF displacement resumes)
            elif cond.ltf_displacement_valid and (
                (bias == HTFBias.BULLISH and ltf_dir == DisplacementDirection.UP) or
                (bias == HTFBias.BEARISH and ltf_dir == DisplacementDirection.DOWN)
            ):
                self._transition(
                    MarketState.TREND_CONTINUATION,
                    "Internal shift invalidated — HTF trend displacement resumes",
                    cond.candle_index, cond.timestamp,
                )

        # ── REVERSAL_PENDING ───────────────────────────────────
        elif s == MarketState.REVERSAL_PENDING:

            # → CONFIRMED_REVERSAL: full reversal sequence must be complete (v2 enforcement)
            # reversal_sequence_complete = all 4 steps: external sweep, opposite disp,
            # acceptance, HTF break. This REPLACES the old 4-boolean check.
            if cond.reversal_sequence_complete:
                self._transition(
                    MarketState.CONFIRMED_REVERSAL,
                    "Reversal sequence complete: external_sweep→opposite_disp→acceptance→HTF_break",
                    cond.candle_index, cond.timestamp,
                )
            # Log conflict event if alignment is COUNTER_REPRICING during pending reversal
            elif hasattr(cond, 'structure_alignment') and cond.structure_alignment is not None:
                from core.models import StructureAlignment
                if cond.structure_alignment == StructureAlignment.COUNTER_REPRICING:
                    logger.info(
                        f"CONFLICT_EVENT @ idx={cond.candle_index}: REVERSAL_PENDING "
                        f"but structure_alignment=COUNTER_REPRICING — sequence incomplete"
                    )

            # → TREND_CONTINUATION: reversal thesis invalidated
            elif not cond.external_liquidity_swept and cond.ltf_displacement_valid and (
                (bias == HTFBias.BULLISH and ltf_dir == DisplacementDirection.UP) or
                (bias == HTFBias.BEARISH and ltf_dir == DisplacementDirection.DOWN)
            ):
                self._transition(
                    MarketState.TREND_CONTINUATION,
                    "Reversal pending invalidated — price moved with HTF bias without break",
                    cond.candle_index, cond.timestamp,
                )

        # ── CONFIRMED_REVERSAL ─────────────────────────────────
        elif s == MarketState.CONFIRMED_REVERSAL:

            # The reversal itself becomes the new trend direction
            # Transition to TREND_CONTINUATION when new structure forms in reversal direction
            if cond.ltf_displacement_valid and not cond.htf_protected_swing_broken:
                # New trend beginning — opposite bias has now taken over
                self._transition(
                    MarketState.TREND_CONTINUATION,
                    "Confirmed reversal transitions to new trend continuation",
                    cond.candle_index, cond.timestamp,
                )

        # ── RANGE ──────────────────────────────────────────────
        elif s == MarketState.RANGE:

            # → TREND_CONTINUATION: clear directional displacement emerges
            if cond.ltf_displacement_valid and cond.acceptance_confirmed:
                self._transition(
                    MarketState.TREND_CONTINUATION,
                    "Range resolves: directional displacement + acceptance",
                    cond.candle_index, cond.timestamp,
                )

        return self.state

    def get_history(self) -> List[StateTransition]:
        return list(self.history)

    def reset(self, state: MarketState = MarketState.TREND_CONTINUATION) -> None:
        self.state = state
        self.history.clear()
        logger.info(f"StateMachine reset → {state.value}")


# ─────────────────────────────────────────────
# ALTERNATING BOS COUNTER
# ─────────────────────────────────────────────

class AlternatingBOSCounter:
    """
    Tracks consecutive alternating BOS events (BULLISH_BOS, BEARISH_BOS alternating).
    Resets if BOS breaks the alternation pattern.
    """

    def __init__(self):
        self.count: int = 0
        self._last: Optional[str] = None

    def update(self, bos: Optional[str]) -> int:
        if bos is None:
            return self.count

        if self._last is None:
            self._last = bos
            self.count = 1
        elif bos != self._last:
            # Alternation confirmed
            self.count += 1
            self._last = bos
        else:
            # Same direction BOS — trend continuation, reset counter
            self.count = 1
            self._last = bos

        return self.count

    def reset(self) -> None:
        self.count = 0
        self._last = None
