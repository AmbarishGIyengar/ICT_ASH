"""
ICT Engine — Main Orchestrator  [v2 — Institutional Upgrade]

v2 Pipeline (extends v1, same module separation):
  Data → HTF Bias → Swing Detection → DealingRange
  → Liquidity (Tiered) → Displacement → Compression → StructureAlignment
  → ReversalSequencer → OrderBlocks → Acceptance → StateMachine
  → Confidence (9-component) → Signal → AI Interpretation

All additions are surgical extensions. Core determinism preserved.
No ML. No direct TREND_CONTINUATION → CONFIRMED_REVERSAL.
Bias stickiness maintained. Illegal transitions blocked.
"""
from __future__ import annotations
from typing import List, Optional, Dict, Tuple
import logging
import json
# ─────────────────────────────────────────────
# LOGGER SETUP  (REQUIRED FOR FASTAPI STARTUP)
# ─────────────────────────────────────────────

logger = logging.getLogger("ICTEngine")

if not logger.handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )

from core.models import (
    Candle, HTFBias, MarketState, SignalDirection,
    DisplacementDirection, SweepType, RiskRegime,
    EngineOutput, PDArray, DealingRange, Timeframe,
    LiquidityLevel, StructureContext, LiquidityTier,
    AcceptanceResult, DisplacementEvent, StructureAlignment,
    VolatilityRegimeV2, PDPosition, ReversalSequenceState,
)
from core.htf_bias import (
    detect_swing_highs, detect_swing_lows,
    mark_protected_swings, build_structure_context,
    compute_htf_bias, detect_bos,
)
from core.state_machine import (
    MarketStateMachine, TransitionConditions, AlternatingBOSCounter,
)
from core.liquidity import (
    build_liquidity_levels, detect_internal_liquidity,
    detect_sweep, detect_displacement, check_acceptance,
    classify_displacement_intent,
)
from core.order_blocks import (
    identify_order_blocks, validate_order_block, select_best_ob,
)
from core.reversal_sequencer import (
    ReversalSequencer, classify_structure_alignment, validate_reversal_sequence,
)
from core.confidence import (
    compute_confidence, classify_risk_regime,
)


# ── Built-in rule-based signal generation (replaces external signals module) ──

def determine_signal_direction(
    htf_bias: "HTFBias",
    state: "MarketState",
    displacement: "DisplacementEvent",
    is_repricing: bool,
    sweep_type=None,
    swept_level=None,
) -> "SignalDirection":
    """
    Deterministic signal direction from engine state.
    LONG/SHORT only when HTF bias and LTF displacement agree and market is trending.
    FLAT in all other cases (repricing, range, reversal pending, insufficient data).
    """
    if is_repricing:
        return SignalDirection.FLAT
    if state in (MarketState.RANGE, MarketState.REVERSAL_PENDING):
        return SignalDirection.FLAT
    if displacement is None or not displacement.valid:
        return SignalDirection.FLAT
    if htf_bias == HTFBias.BULLISH and displacement.direction == DisplacementDirection.UP:
        return SignalDirection.LONG
    if htf_bias == HTFBias.BEARISH and displacement.direction == DisplacementDirection.DOWN:
        return SignalDirection.SHORT
    return SignalDirection.FLAT


def compute_entry_zone(
    close: float,
    displacement: "DisplacementEvent",
    pd_array,
    atr: float,
    signal: "SignalDirection",
) -> Tuple[float, float]:
    """ATR-based entry corridor around current price."""
    if atr is None or atr <= 0:
        atr = max(abs(close) * 0.001, 1.0)
    if signal == SignalDirection.LONG:
        return (round(close - 0.25 * atr, 2), round(close, 2))
    if signal == SignalDirection.SHORT:
        return (round(close, 2), round(close + 0.25 * atr, 2))
    return (round(close, 2), round(close, 2))


def compute_stop_loss(
    signal: "SignalDirection",
    swing_highs: list,
    swing_lows: list,
    close: float,
    atr: float,
) -> float:
    """Stop loss placed beyond last protected swing + ATR buffer."""
    if atr is None or atr <= 0:
        atr = max(abs(close) * 0.001, 1.0)
    if signal == SignalDirection.LONG:
        conf_lows = [s for s in (swing_lows or []) if s.confirmed]
        if conf_lows:
            return round(conf_lows[-1].price - 0.1 * atr, 2)
        return round(close - atr, 2)
    if signal == SignalDirection.SHORT:
        conf_highs = [s for s in (swing_highs or []) if s.confirmed]
        if conf_highs:
            return round(conf_highs[-1].price + 0.1 * atr, 2)
        return round(close + atr, 2)
    return round(close, 2)


# ✅ FIXED IMPORT (utils → core)
from core.technicals import (
    compute_atr,
    classify_volatility_regime,
    classify_volatility_regime_v2,
    detect_compression,
)


# ─────────────────────────────────────────────
# ENGINE CONFIGURATION  (v2)
# ─────────────────────────────────────────────

class EngineConfig:
    def __init__(
        self,
        atr_period: int = 14,
        displacement_threshold: float = 0.6,
        acceptance_n: int = 2,
        min_rr: float = 2.0,
        htf_timeframe: Timeframe = Timeframe.H4,
        ltf_timeframe: Timeframe = Timeframe.M15,
        vol_lookback: int = 50,
        ob_quality_threshold: float = 65.0,
        compression_lookback: int = 50,
    ):
        self.atr_period = atr_period
        self.displacement_threshold = displacement_threshold
        self.acceptance_n = acceptance_n
        self.min_rr = min_rr
        self.htf_timeframe = htf_timeframe
        self.ltf_timeframe = ltf_timeframe
        self.vol_lookback = vol_lookback
        self.ob_quality_threshold = ob_quality_threshold
        self.compression_lookback = compression_lookback


# ─────────────────────────────────────────────
# MULTI-TIMEFRAME ENGINE  (v2)
# ─────────────────────────────────────────────

class ICTEngine:
    """
    Institutional-grade deterministic ICT multi-timeframe trading engine.
    v2: Adds liquidity hierarchy, OB quality filter, dealing range PD,
        compression detection, MTF conflict resolution, reversal sequencing,
        and 9-component confidence model.
    """

    def __init__(
        self,
        symbol: str,
        config: Optional[EngineConfig] = None,
        ai_interpreter=None,
    ):
        self.symbol = symbol
        self.config = config or EngineConfig()
        self.ai_interpreter = ai_interpreter

        # Persistent state across incremental updates
        self._state_machine = MarketStateMachine()
        self._bos_counter = AlternatingBOSCounter()
        self._reversal_sequencer = ReversalSequencer()
        self._last_htf_bias: HTFBias = HTFBias.TRANSITIONAL
        self._last_displacement: DisplacementDirection = DisplacementDirection.NONE
        self._active_liquidity_levels: List[LiquidityLevel] = []
        # Track all LTF displacements for OB identification
        self._displacement_history: List[DisplacementEvent] = []

        logger.info(
            f"ICTEngine v2 initialized | symbol={symbol} "
            f"| htf={self.config.htf_timeframe.value}"
        )

    # ─────────────────────────────────────────
    # MAIN RUN LOOP  (v2)
    # ─────────────────────────────────────────

    def run(
        self,
        htf_candles: List[Candle],
        ltf_candles: List[Candle],
    ) -> EngineOutput:
        if len(htf_candles) < 5 or len(ltf_candles) < 5:
            raise ValueError("Insufficient candle data (minimum 5 bars per timeframe)")

        cfg = self.config
        current_candle = ltf_candles[-1]
        current_idx = len(ltf_candles) - 1

        # ── Step 1: HTF Structure & Bias ──────────────────────
        htf_atr = compute_atr(htf_candles, cfg.atr_period)
        htf_swings_h, htf_swings_l = detect_swing_highs(htf_candles), detect_swing_lows(htf_candles)
        mark_protected_swings(htf_swings_h, htf_swings_l)
        htf_context = build_structure_context(htf_swings_h, htf_swings_l, self._last_displacement)

        htf_bias = compute_htf_bias(htf_context, htf_candles[-1].close)
        if htf_bias != HTFBias.TRANSITIONAL:
            self._last_htf_bias = htf_bias
        else:
            htf_bias = self._last_htf_bias   # Bias sticky — no flip without protected swing break

        # ── Step 2: Dealing Range  (v2 — Upgrade 3) ───────────
        dealing_range = self._build_dealing_range(htf_context, current_candle.timestamp)
        _pd_str = dealing_range.classify_price(current_candle.close) if dealing_range else "EQUILIBRIUM"
        pd_position = PDPosition(_pd_str)

        # ── Step 3: HTF Protected Swing Break ─────────────────
        htf_protected_swing_broken = self._check_protected_swing_break(current_candle, htf_context)

        # ── Step 4: LTF ATR & Structure ───────────────────────
        ltf_atr = compute_atr(ltf_candles, cfg.atr_period)
        ltf_swings_h = detect_swing_highs(ltf_candles)
        ltf_swings_l = detect_swing_lows(ltf_candles)
        current_atr = ltf_atr[-1] if ltf_atr else 1.0

        # ── Step 5: Compression Detection  (v2 — Upgrade 4) ───
        compression = detect_compression(ltf_candles, ltf_atr, atr_lookback=cfg.compression_lookback)
        vol_regime_v2 = classify_volatility_regime_v2(ltf_atr, ltf_candles, lookback=cfg.compression_lookback)
        # Legacy regime for backcompat
        vol_regime_legacy = classify_volatility_regime(ltf_atr, cfg.vol_lookback)

        # ── Step 6: Displacement Detection ────────────────────
        displacement = detect_displacement(
            current_candle, current_atr, current_idx, cfg.displacement_threshold
        )
        if displacement.valid:
            self._last_displacement = displacement.direction
            self._displacement_history.append(displacement)

        # ── Step 7: Liquidity — Tiered  (v2 — Upgrade 1) ──────
        htf_liq = build_liquidity_levels(htf_swings_h, htf_swings_l)   # External
        ltf_internal_liq = detect_internal_liquidity(ltf_candles)        # Internal
        all_levels = htf_liq + ltf_internal_liq + self._active_liquidity_levels

        swept, swept_level = detect_sweep(current_candle, all_levels, current_idx)

        # Determine liquidity tier — EXTERNAL overrides INTERNAL always
        if swept_level:
            sweep_type = swept_level.sweep_type
            liquidity_tier = (
                LiquidityTier.EXTERNAL if sweep_type == SweepType.EXTERNAL
                else LiquidityTier.INTERNAL
            )
        else:
            sweep_type = SweepType.NONE
            liquidity_tier = LiquidityTier.NONE

        external_swept = swept and sweep_type == SweepType.EXTERNAL

        # ── Step 8: Structure Alignment  (v2 — Upgrade 5) ─────
        structure_alignment = classify_structure_alignment(
            htf_bias,
            displacement.direction,
            displacement.valid,
            htf_protected_swing_broken,
        )
        # Log conflict events
        if structure_alignment == StructureAlignment.COUNTER_REPRICING and displacement.valid:
            logger.info(
                f"MTF_CONFLICT @ idx={current_idx} | COUNTER_REPRICING | "
                f"HTF={htf_bias.value} LTF_disp={displacement.direction.value}"
            )

        # ── Step 9: Reversal Sequence  (v2 — Upgrade 6) ───────
        # Determine if LTF displacement is opposing HTF bias
        opposing_disp = (
            (htf_bias == HTFBias.BEARISH and displacement.direction == DisplacementDirection.UP)
            or (htf_bias == HTFBias.BULLISH and displacement.direction == DisplacementDirection.DOWN)
        )

        # Acceptance check (needed for reversal sequence Step 3)
        acceptance_level = self._determine_acceptance_level(htf_context, displacement, current_candle)
        acceptance = check_acceptance(
            ltf_candles, level=acceptance_level,
            direction=displacement.direction, n_required=cfg.acceptance_n
        )

        rev_seq = self._reversal_sequencer.update(
            candle_index=current_idx,
            timestamp=current_candle.timestamp,
            htf_bias=htf_bias,
            sweep_type=sweep_type,
            liquidity_tier=liquidity_tier,
            displacement=displacement,
            acceptance=acceptance,
            htf_protected_swing_broken=htf_protected_swing_broken,
        )

        # Stateless gate: reversal only if full sequence complete
        reversal_sequence_complete = validate_reversal_sequence(
            external_swept=rev_seq.external_swept,
            displacement_opposing=rev_seq.displacement_confirmed,
            acceptance_confirmed=rev_seq.acceptance_confirmed,
            htf_swing_broken=rev_seq.structural_confirmed,
        )

        # ── Step 10: Repricing / Reversal Classification ───────
        is_repricing, is_reversal = classify_displacement_intent(
            htf_bias, displacement,
            htf_protected_swing_broken,
            external_swept,
            acceptance,
        )
        # Additional gate: reversal only if full sequence complete
        if is_reversal and not reversal_sequence_complete:
            is_reversal = False
            logger.info(
                f"REVERSAL BLOCKED @ idx={current_idx} — sequence incomplete "
                f"({rev_seq.steps_completed}/4 steps)"
            )

        # ── Step 11: BOS Detection ─────────────────────────────
        ltf_bos = detect_bos(ltf_candles, ltf_swings_h, ltf_swings_l, current_idx)
        alternating_bos_count = self._bos_counter.update(ltf_bos)

        # ── Step 12: State Machine ─────────────────────────────
        cond = TransitionConditions(
            current_state=self._state_machine.state,
            htf_bias=htf_bias,
            ltf_displacement_direction=displacement.direction,
            ltf_displacement_valid=displacement.valid,
            ltf_bos_detected=ltf_bos,
            htf_protected_swing_broken=htf_protected_swing_broken,
            external_liquidity_swept=external_swept,
            acceptance_confirmed=acceptance.confirmed,
            volatility_regime=vol_regime_legacy,
            alternating_bos_count=alternating_bos_count,
            candle_index=current_idx,
            timestamp=current_candle.timestamp,
            # v2
            structure_alignment=structure_alignment,
            liquidity_tier=liquidity_tier,
            reversal_sequence_complete=reversal_sequence_complete,
        )
        new_state = self._state_machine.evaluate(cond)

        # ── Step 13: Order Blocks  (v2 — Upgrade 2) ───────────
        reversal_mode = new_state in (
            MarketState.REVERSAL_PENDING, MarketState.CONFIRMED_REVERSAL
        )
        obs = identify_order_blocks(
            ltf_candles, ltf_swings_h, ltf_swings_l,
            self._displacement_history[-20:]  # Use recent displacements only
        )
        validated_obs = []
        for ob in obs:
            validated = validate_order_block(
                ob, displacement, ltf_bos, htf_bias, ltf_candles, reversal_mode
            )
            validated_obs.append(validated)

        # Get best valid OB for signal generation
        signal_dir_str = "FLAT"  # Placeholder before signal computed
        best_ob = None
        ob_quality = 0.0

        # ── Step 14: Signal Direction ──────────────────────────
        signal = determine_signal_direction(
            htf_bias, new_state, displacement, is_repricing, sweep_type, swept_level
        )

        # Now find best OB for this signal direction
        if signal != SignalDirection.FLAT:
            best_ob = select_best_ob(
                validated_obs, current_candle.close,
                signal.value, cfg.ob_quality_threshold
            )
            ob_quality = best_ob.quality_score if best_ob else 0.0

        # ── Step 15: Entry / Stop / Target ────────────────────
        # Use OB zone for entry if available; else ATR-based zone
        if best_ob and best_ob.is_valid:
            entry_zone = (round(best_ob.low, 2), round(best_ob.high, 2))
        else:
            entry_zone = compute_entry_zone(
                current_candle.close, displacement,
                PDArray(dealing_range.high, dealing_range.low) if dealing_range else None,
                current_atr, signal
            )

        stop_loss = compute_stop_loss(signal, ltf_swings_h, ltf_swings_l, current_candle.close, current_atr)

        # Target selection: prefer external liquidity pools  (v2 — Upgrade 1)
        target = self._compute_target_v2(
            signal, entry_zone, stop_loss,
            htf_swings_h, htf_swings_l,
            ltf_swings_h, ltf_swings_l,
            dealing_range, current_atr,
        )

        # ── Step 16: Confidence (9-component)  (v2 — Upgrade 7) ─
        confidence = compute_confidence(
            htf_bias=htf_bias,
            signal=signal,
            sweep_type=sweep_type,
            displacement=displacement,
            acceptance=acceptance,
            pd_array=None,  # DealingRange used instead
            current_price=current_candle.close,
            volatility_regime=vol_regime_legacy,
            state=new_state,
            # v2 params
            liquidity_tier=liquidity_tier,
            ob_quality=ob_quality,
            structure_alignment=structure_alignment,
            volatility_regime_v2=vol_regime_v2,
            dealing_range=dealing_range,
        )

        risk_regime = classify_risk_regime(htf_bias, signal, new_state, confidence.final_confidence)

        # ── Step 17: Assemble Output  (v2 — Upgrade 8) ────────
        output = EngineOutput(
            symbol=self.symbol,
            timeframe=cfg.ltf_timeframe,
            timestamp=current_candle.timestamp,
            htf_bias=htf_bias,
            state=new_state,
            sweep=swept,
            sweep_type=sweep_type,
            displacement=displacement.valid,
            displacement_direction=displacement.direction,
            repricing=is_repricing,
            signal=signal,
            entry_zone=entry_zone,
            stop_loss=stop_loss,
            target=target,
            confidence=confidence.final_confidence,
            risk_regime=risk_regime,
            # v1 component scores
            htf_score=confidence.htf_score,
            liquidity_score=confidence.liquidity_score,
            displacement_score=confidence.displacement_score,
            acceptance_score=confidence.acceptance_score,
            pd_score=confidence.pd_score,
            regime_score=confidence.regime_score,
            # v2 fields
            liquidity_tier=liquidity_tier,
            ob_quality_score=ob_quality,
            structure_alignment=structure_alignment,
            volatility_regime_v2=vol_regime_v2,
            dealing_range_high=dealing_range.high if dealing_range else 0.0,
            dealing_range_low=dealing_range.low if dealing_range else 0.0,
            equilibrium_level=dealing_range.equilibrium if dealing_range else 0.0,
            pd_position=pd_position,
            reversal_sequence=rev_seq,
            # v2 component scores
            liquidity_tier_score=confidence.liquidity_tier_score,
            ob_quality_component=confidence.ob_quality_score,
            structure_alignment_score=confidence.structure_alignment_score,
            state_history=self._state_machine.get_history(),
            notes=self._generate_notes(
                compression, structure_alignment, liquidity_tier, rev_seq, ob_quality
            ),
        )

        logger.info(
            f"[{self.symbol}] bias={htf_bias.value} state={new_state.value} "
            f"signal={signal.value} tier={liquidity_tier.value} "
            f"align={structure_alignment.value} conf={confidence.final_confidence:.1f}"
        )

        return output

    # ─────────────────────────────────────────
    # BACKTESTING INTERFACE
    # ─────────────────────────────────────────

    def run_backtest(
        self,
        htf_candles: List[Candle],
        ltf_candles: List[Candle],
        min_warmup: int = 20,
    ) -> List[EngineOutput]:
        results: List[EngineOutput] = []
        n_ltf = len(ltf_candles)

        for i in range(min_warmup, n_ltf):
            ltf_window = ltf_candles[:i + 1]
            current_ts = ltf_window[-1].timestamp
            htf_window = [c for c in htf_candles if c.timestamp <= current_ts]
            if len(htf_window) < 5:
                continue
            try:
                output = self.run(htf_window, ltf_window)
                results.append(output)
            except Exception as e:
                logger.warning(f"Backtest bar {i} skipped: {e}")

        logger.info(f"Backtest complete | {len(results)} outputs")
        return results

    # ─────────────────────────────────────────
    # v2 HELPERS
    # ─────────────────────────────────────────

    def _build_dealing_range(
        self,
        context: StructureContext,
        timestamp: int,
    ) -> Optional[DealingRange]:
        """
        Dealing Range = last confirmed HTF swing high to last confirmed HTF swing low.
        Must use HTF swings — never micro/LTF swings.
        """
        if context.sh_current and context.sl_current:
            return DealingRange(
                high=context.sh_current.price,
                low=context.sl_current.price,
                formed_at=timestamp,
            )
        return None

    def _compute_target_v2(
        self,
        signal: SignalDirection,
        entry_zone: Tuple[float, float],
        stop_loss: float,
        htf_swings_h: list,
        htf_swings_l: list,
        ltf_swings_h: list,
        ltf_swings_l: list,
        dealing_range: Optional[DealingRange],
        atr: float,
        min_rr: float = 2.0,
    ) -> float:
        """
        Target selection hierarchy (v2 — external liquidity prioritized):
        1. HTF external liquidity pool (swing high/low on HTF)
        2. LTF structural swing
        3. Minimum 2R from entry

        External liquidity must carry more structural importance in target selection.
        """
        entry_mid = (entry_zone[0] + entry_zone[1]) / 2
        risk = abs(entry_mid - stop_loss)
        if risk == 0:
            return round(entry_mid, 2)

        conf_htf_highs = [s for s in htf_swings_h if s.confirmed]
        conf_htf_lows = [s for s in htf_swings_l if s.confirmed]
        conf_ltf_highs = [s for s in ltf_swings_h if s.confirmed]
        conf_ltf_lows = [s for s in ltf_swings_l if s.confirmed]

        if signal == SignalDirection.SHORT:
            # Priority: HTF swing low (external SSL pool)
            if conf_htf_lows:
                t = conf_htf_lows[-1].price
                if (entry_mid - t) >= min_rr * risk:
                    return round(t, 2)
            # Fallback: LTF swing low
            if conf_ltf_lows:
                t = conf_ltf_lows[-1].price
                if (entry_mid - t) >= min_rr * risk:
                    return round(t, 2)
            return round(entry_mid - min_rr * risk, 2)

        elif signal == SignalDirection.LONG:
            # Priority: HTF swing high (external BSL pool)
            if conf_htf_highs:
                t = conf_htf_highs[-1].price
                if (t - entry_mid) >= min_rr * risk:
                    return round(t, 2)
            # Fallback: LTF swing high
            if conf_ltf_highs:
                t = conf_ltf_highs[-1].price
                if (t - entry_mid) >= min_rr * risk:
                    return round(t, 2)
            return round(entry_mid + min_rr * risk, 2)

        return round(entry_mid, 2)

    def _check_protected_swing_break(
        self, current_candle: Candle, context: StructureContext
    ) -> bool:
        if context.sh_current and current_candle.close > context.sh_current.price:
            logger.info(f"HTF protected SH broken @ {context.sh_current.price:.2f}")
            return True
        if context.sl_current and current_candle.close < context.sl_current.price:
            logger.info(f"HTF protected SL broken @ {context.sl_current.price:.2f}")
            return True
        return False

    def _determine_acceptance_level(
        self, context: StructureContext, displacement: DisplacementEvent, candle: Candle
    ) -> float:
        if displacement.direction == DisplacementDirection.UP:
            return context.sh_current.price if context.sh_current else candle.close
        elif displacement.direction == DisplacementDirection.DOWN:
            return context.sl_current.price if context.sl_current else candle.close
        return candle.close

    def _generate_notes(
        self, compression, structure_alignment, liquidity_tier, rev_seq, ob_quality
    ) -> List[str]:
        notes = []
        if compression.is_compressed:
            notes.append(
                f"COMPRESSION ACTIVE: {compression.compression_score}/3 criteria "
                f"(atr={compression.atr_compressed}, body={compression.body_shrinking}, "
                f"range={compression.range_tightening})"
            )
        if structure_alignment == StructureAlignment.COUNTER_REPRICING:
            notes.append("MTF CONFLICT: LTF opposing HTF bias — COUNTER_REPRICING, not reversal")
        if liquidity_tier == LiquidityTier.EXTERNAL:
            notes.append("EXTERNAL liquidity swept — institutional priority level")
        if rev_seq.steps_completed > 0 and not rev_seq.sequence_complete:
            notes.append(f"REVERSAL SEQ: {rev_seq.steps_completed}/4 steps complete")
        if rev_seq.sequence_complete:
            notes.append("REVERSAL SEQ COMPLETE: All 4 institutional conditions met")
        if ob_quality >= 65:
            notes.append(f"OB QUALITY: {ob_quality:.0f}/100 — qualifies for signal generation")
        elif ob_quality > 0:
            notes.append(f"OB QUALITY: {ob_quality:.0f}/100 — below threshold, OB excluded")
        return notes

    def with_ai_interpretation(self, output: EngineOutput) -> dict:
        """AI layer is read-only post-processing. Never mutates EngineOutput."""
        output_dict = output.to_dict()
        if self.ai_interpreter:
            interpretation = self.ai_interpreter.interpret(output_dict)
            output_dict["AI_INTERPRETATION"] = interpretation
        return output_dict
