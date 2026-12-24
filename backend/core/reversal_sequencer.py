"""
ICT Engine — Reversal Sequence Validator  [v2 — Upgrade 6]

Liquidity Engineering Sequencing:
  Reversal cannot trigger from HTF break alone.
  All four steps must be completed IN SEQUENCE. No shortcuts.

  Step 1: External liquidity sweep        (EXTERNAL tier required)
  Step 2: Displacement opposite HTF bias  (valid displacement, opposing direction)
  Step 3: Acceptance beyond protected level (N closes beyond key level)
  Step 4: Structural confirmation          (HTF protected swing broken)

If any step is skipped or occurs out of order → reversal is invalid.
Sequence resets if price invalidates prior steps.
"""
from __future__ import annotations
from typing import List, Optional
import logging

from core.models import (
    HTFBias, DisplacementDirection, LiquidityTier,
    ReversalSequenceState, DisplacementEvent, AcceptanceResult, SweepType,
)

logger = logging.getLogger("ict.reversal_seq")


class ReversalSequencer:
    """
    Tracks and validates the four-step reversal sequence.
    Persistent across bars — call update() each bar.
    Resets if invalidation conditions are met.
    """

    def __init__(self):
        self.state = ReversalSequenceState()
        self._step_bar: List[Optional[int]] = [None, None, None, None]  # bar index each step completed

    def update(
        self,
        candle_index: int,
        timestamp: int,
        htf_bias: HTFBias,
        sweep_type: SweepType,
        liquidity_tier: LiquidityTier,
        displacement: DisplacementEvent,
        acceptance: AcceptanceResult,
        htf_protected_swing_broken: bool,
    ) -> ReversalSequenceState:
        """
        Evaluate current bar and advance sequence state if applicable.

        Sequential validation rules:
        - Step 1 must precede Step 2
        - Step 2 must precede Step 3
        - Step 3 must precede Step 4
        - Out-of-order steps are ignored
        - Sequence resets if:
            • with-bias displacement occurs after Step 1 but before Step 4
            • HTF bias reasserts without protected swing break
        """
        seq = self.state

        # ── Invalidation Check ────────────────────────────────────
        # If price moves WITH HTF bias after external sweep but before completion,
        # the reversal thesis is invalidated → reset
        if seq.external_swept and not seq.sequence_complete:
            with_bias = (
                (htf_bias == HTFBias.BEARISH and displacement.direction == DisplacementDirection.DOWN)
                or (htf_bias == HTFBias.BULLISH and displacement.direction == DisplacementDirection.UP)
            )
            if displacement.valid and with_bias and not htf_protected_swing_broken:
                logger.info(
                    f"REVERSAL SEQ RESET @ idx={candle_index} | "
                    f"with-bias displacement reasserts HTF trend"
                )
                self.reset()
                return self.state

        # ── Step 1: External Liquidity Sweep ─────────────────────
        if not seq.external_swept:
            if sweep_type == SweepType.EXTERNAL or liquidity_tier == LiquidityTier.EXTERNAL:
                seq.external_swept = True
                seq.last_updated = timestamp
                self._step_bar[0] = candle_index
                logger.info(f"REVERSAL SEQ Step 1/4 @ idx={candle_index}: External liquidity swept")

        # ── Step 2: Opposing Displacement ─────────────────────────
        elif not seq.displacement_confirmed:
            opposing = (
                (htf_bias == HTFBias.BEARISH and displacement.direction == DisplacementDirection.UP)
                or (htf_bias == HTFBias.BULLISH and displacement.direction == DisplacementDirection.DOWN)
            )
            if displacement.valid and opposing:
                seq.displacement_confirmed = True
                seq.last_updated = timestamp
                self._step_bar[1] = candle_index
                logger.info(
                    f"REVERSAL SEQ Step 2/4 @ idx={candle_index}: "
                    f"Opposing displacement confirmed ({displacement.direction.value} vs {htf_bias.value})"
                )

        # ── Step 3: Acceptance Beyond Protected Level ─────────────
        elif not seq.acceptance_confirmed:
            if acceptance.confirmed:
                seq.acceptance_confirmed = True
                seq.last_updated = timestamp
                self._step_bar[2] = candle_index
                logger.info(
                    f"REVERSAL SEQ Step 3/4 @ idx={candle_index}: "
                    f"Acceptance confirmed ({acceptance.closes_beyond}/{acceptance.required} closes)"
                )

        # ── Step 4: Structural Confirmation ──────────────────────
        elif not seq.structural_confirmed:
            if htf_protected_swing_broken:
                seq.structural_confirmed = True
                seq.last_updated = timestamp
                self._step_bar[3] = candle_index
                logger.info(
                    f"REVERSAL SEQ Step 4/4 @ idx={candle_index}: "
                    f"HTF protected swing broken — REVERSAL SEQUENCE COMPLETE"
                )

        return self.state

    def reset(self) -> None:
        self.state.reset()
        self._step_bar = [None, None, None, None]

    @property
    def complete(self) -> bool:
        return self.state.sequence_complete

    def steps_info(self) -> dict:
        return {
            **self.state.to_dict(),
            "step_bars": self._step_bar,
        }


# ─────────────────────────────────────────────
# VALIDATE REVERSAL SEQUENCE  (stateless check)
# ─────────────────────────────────────────────

def validate_reversal_sequence(
    external_swept: bool,
    displacement_opposing: bool,
    acceptance_confirmed: bool,
    htf_swing_broken: bool,
) -> bool:
    """
    Stateless reversal sequence validator.
    Returns True ONLY if all four conditions are met.
    Used as a final gate before allowing CONFIRMED_REVERSAL state.

    This is the strict institutional check — no shortcuts.
    """
    if not external_swept:
        return False
    if not displacement_opposing:
        return False
    if not acceptance_confirmed:
        return False
    if not htf_swing_broken:
        return False
    return True


# ─────────────────────────────────────────────
# STRUCTURE ALIGNMENT CLASSIFIER
# ─────────────────────────────────────────────

def classify_structure_alignment(
    htf_bias: HTFBias,
    ltf_displacement_direction: DisplacementDirection,
    ltf_displacement_valid: bool,
    htf_protected_swing_broken: bool,
) -> "StructureAlignment":
    """
    Compute HTF/LTF structure alignment state:

    ALIGNED:
      HTF BEARISH + LTF displacement DOWN (both bearish)
      HTF BULLISH + LTF displacement UP   (both bullish)

    COUNTER_REPRICING:
      HTF BEARISH + LTF displacement UP without HTF break
      HTF BULLISH + LTF displacement DOWN without HTF break

    TRANSITIONAL:
      HTF = TRANSITIONAL, or no valid displacement, or displacement
      with concurrent HTF break (that's a reversal, not a conflict)
    """
    from core.models import StructureAlignment

    if htf_bias == HTFBias.TRANSITIONAL or not ltf_displacement_valid:
        return StructureAlignment.TRANSITIONAL

    if htf_bias == HTFBias.BEARISH:
        if ltf_displacement_direction == DisplacementDirection.DOWN:
            return StructureAlignment.ALIGNED
        elif ltf_displacement_direction == DisplacementDirection.UP and not htf_protected_swing_broken:
            return StructureAlignment.COUNTER_REPRICING

    elif htf_bias == HTFBias.BULLISH:
        if ltf_displacement_direction == DisplacementDirection.UP:
            return StructureAlignment.ALIGNED
        elif ltf_displacement_direction == DisplacementDirection.DOWN and not htf_protected_swing_broken:
            return StructureAlignment.COUNTER_REPRICING

    return StructureAlignment.TRANSITIONAL
