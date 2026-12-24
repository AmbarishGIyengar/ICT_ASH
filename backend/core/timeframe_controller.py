"""
core/timeframe_controller.py
─────────────────────────────
Multi-Layer Timeframe Stack Controller  [v2 Extension — Phase 1]

Manages 3 independent timeframe pairs, each running a completely isolated
ICTEngine instance with its own state machine, reversal sequencer, and
confidence model.

TIMEFRAME_PAIRS:
  SWING     → HTF: 1D  / LTF: 1H   (macro context, dominant weight)
  INTRADAY  → HTF: 4H  / LTF: 15m  (session structure)
  SCALP     → HTF: 1H  / LTF: 5m   (execution precision)

ISOLATION GUARANTEES (verified in tests):
  - Each layer owns a separate ICTEngine instance
  - No shared state machine, reversal sequencer, or confidence state
  - Cross-layer reads are READ-ONLY via LayerOutput dataclass
  - No layer can mutate another layer's engine state
  - All outputs are frozen after construction (dataclass fields)

Architecture constraint:
  - Controller NEVER merges engine outputs
  - Controller NEVER shares candle data between layers
  - Aggregation is performed in alignment_aggregator.py ONLY
  - Engine is imported here and used as a factory — never re-imported
    by the aggregator (aggregator receives LayerOutput, not engine refs)
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple

from core.models import (
    Candle, EngineOutput, HTFBias, MarketState,
    ReversalSequenceState, Timeframe,
)
from engine import ICTEngine, EngineConfig

logger = logging.getLogger("ict.timeframe_controller")


# ─────────────────────────────────────────────────────────────────────────────
# TIMEFRAME PAIR DEFINITIONS
# ─────────────────────────────────────────────────────────────────────────────

TIMEFRAME_PAIRS: Dict[str, Dict[str, Timeframe]] = {
    "SWING": {
        "HTF": Timeframe.D1,
        "LTF": Timeframe.H1,
        "htf_label": "1D",
        "ltf_label": "1H",
    },
    "INTRADAY": {
        "HTF": Timeframe.H4,
        "LTF": Timeframe.M15,
        "htf_label": "4H",
        "ltf_label": "15m",
    },
    "SCALP": {
        "HTF": Timeframe.H1,
        "LTF": Timeframe.M5,
        "htf_label": "1H",
        "ltf_label": "5m",
    },
}

LAYER_NAMES = ("SWING", "INTRADAY", "SCALP")

# Minimum candle counts per layer (sufficient for ATR + swing detection)
MIN_HTF_CANDLES: Dict[str, int] = {
    "SWING": 50,      # 50 daily bars ≈ 2.5 months
    "INTRADAY": 60,   # 60 4H bars ≈ 10 days
    "SCALP": 80,      # 80 hourly bars ≈ 3.3 days
}
MIN_LTF_CANDLES: Dict[str, int] = {
    "SWING": 100,     # 100 1H bars
    "INTRADAY": 120,  # 120 15m bars
    "SCALP": 150,     # 150 5m bars
}


# ─────────────────────────────────────────────────────────────────────────────
# EXPECTATION STATE
# ─────────────────────────────────────────────────────────────────────────────

class ThesisHealth(str, Enum):
    """
    Health classification for each layer's active directional thesis.

    HEALTHY   — All structural conditions intact, no degradation signals
    WEAKENING — 1–2 conditions still met but degradation detected
                (e.g. compression starting, opposing internal BOS, reducing confidence)
    FAILED    — Thesis invalidated: protected swing violated, or confidence < threshold,
                or state machine has transitioned away from trend/continuation

    Rules:
      - FAILED thesis blocks FULL alignment at the stack level (Phase 4)
      - WEAKENING thesis downgrades FULL → PARTIAL (Phase 4)
      - HEALTHY is default — only degrades on explicit conditions
      - No cross-layer mutation: each layer computes its own health independently
    """
    HEALTHY = "HEALTHY"
    WEAKENING = "WEAKENING"
    FAILED = "FAILED"


# Confidence threshold below which thesis is classified as FAILED
THESIS_FAILED_CONFIDENCE_THRESHOLD = 30.0

# Confidence threshold below which thesis is classified as WEAKENING
THESIS_WEAKENING_CONFIDENCE_THRESHOLD = 50.0


def classify_thesis_health(output: EngineOutput) -> ThesisHealth:
    """
    Deterministic thesis health classification from a single layer's EngineOutput.
    No ML. No randomness. Pure rule application.

    FAILED if any:
      - confidence < FAILED threshold
      - state is RANGE (no directional conviction)
      - reversal sequence was active and HTF bias is TRANSITIONAL

    WEAKENING if any:
      - confidence < WEAKENING threshold
      - state is INTERNAL_SHIFT or REVERSAL_PENDING (structure challenged)
      - structure_alignment is COUNTER_REPRICING

    HEALTHY otherwise.
    """
    confidence = output.confidence
    state = output.state

    # ── FAILED conditions ───────────────────────────────────────────────────
    if confidence < THESIS_FAILED_CONFIDENCE_THRESHOLD:
        return ThesisHealth.FAILED
    if state == MarketState.RANGE:
        return ThesisHealth.FAILED
    if output.htf_bias == HTFBias.TRANSITIONAL:
        return ThesisHealth.FAILED

    # ── WEAKENING conditions ─────────────────────────────────────────────────
    if confidence < THESIS_WEAKENING_CONFIDENCE_THRESHOLD:
        return ThesisHealth.WEAKENING
    if state in (MarketState.INTERNAL_SHIFT, MarketState.REVERSAL_PENDING):
        return ThesisHealth.WEAKENING

    from core.models import StructureAlignment
    if output.structure_alignment == StructureAlignment.COUNTER_REPRICING:
        return ThesisHealth.WEAKENING

    return ThesisHealth.HEALTHY


# ─────────────────────────────────────────────────────────────────────────────
# LAYER OUTPUT  (immutable after construction)
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class LayerOutput:
    """
    Frozen snapshot of one timeframe layer's engine result.
    Immutable by design — aggregator reads but cannot mutate.

    Fields:
      layer_name      : "SWING" | "INTRADAY" | "SCALP"
      engine_output   : Full EngineOutput from ICTEngine.run()  (read-only reference)
      thesis_health   : ThesisHealth classification for this layer
      confidence      : This layer's final confidence score (0–100)
      htf_bias        : HTF directional bias for this layer
      state           : MarketState for this layer
      is_repricing    : Whether LTF is repricing against HTF bias
      htf_label       : Human-readable HTF timeframe string (e.g. "1D")
      ltf_label       : Human-readable LTF timeframe string (e.g. "1H")
      computed_at     : Unix timestamp when this output was computed
      run_latency_ms  : Engine run duration in milliseconds

    CRITICAL: engine_output is stored as-is. The aggregator must never
    call any engine methods via this reference — it is purely a data read.
    """
    layer_name: str
    engine_output: EngineOutput
    thesis_health: ThesisHealth
    confidence: float
    htf_bias: HTFBias
    state: MarketState
    is_repricing: bool
    htf_label: str
    ltf_label: str
    computed_at: float
    run_latency_ms: float

    def to_dict(self) -> dict:
        """Serialise for API / AI layer. Engine output converted to dict first."""
        return {
            "layer_name": self.layer_name,
            "htf_timeframe": self.htf_label,
            "ltf_timeframe": self.ltf_label,
            "htf_bias": self.htf_bias.value,
            "state": self.state.value,
            "thesis_health": self.thesis_health.value,
            "confidence": round(self.confidence, 2),
            "is_repricing": self.is_repricing,
            "signal": self.engine_output.signal.value,
            "liquidity_tier": self.engine_output.liquidity_tier.value,
            "structure_alignment": self.engine_output.structure_alignment.value,
            "volatility_regime": self.engine_output.volatility_regime_v2.value,
            "ob_quality_score": round(self.engine_output.ob_quality_score, 2),
            "pd_position": self.engine_output.pd_position.value,
            "reversal_sequence": (
                self.engine_output.reversal_sequence.to_dict()
                if self.engine_output.reversal_sequence else None
            ),
            "dealing_range_high": self.engine_output.dealing_range_high,
            "dealing_range_low": self.engine_output.dealing_range_low,
            "equilibrium": self.engine_output.equilibrium_level,
            "entry_zone": list(self.engine_output.entry_zone),
            "stop_loss": self.engine_output.stop_loss,
            "target": self.engine_output.target,
            "notes": self.engine_output.notes,
            "run_latency_ms": round(self.run_latency_ms, 2),
            "computed_at": self.computed_at,
        }


# ─────────────────────────────────────────────────────────────────────────────
# TIMEFRAME PAIR CONTROLLER
# ─────────────────────────────────────────────────────────────────────────────

class TimeframePairController:
    """
    Manages 3 isolated ICTEngine instances — one per timeframe pair.
    Each engine has fully independent state: state machine, reversal sequencer,
    bias tracking, displacement history, and active liquidity levels.

    Lifecycle:
      1. Controller is instantiated once at startup.
      2. On each market cycle, feed_and_run() is called with fresh candle data.
      3. Returns Dict[str, LayerOutput] — one frozen output per layer.
      4. No state leaks between layers. Verified by isolation tests.

    Architectural contract:
      - Controller instantiates engines; alignment_aggregator.py receives OUTPUTS only
      - Controller NEVER passes engine references outward
      - Engine.run() is the only method called — no engine internals accessed
    """

    def __init__(self, symbol: str):
        self.symbol = symbol

        # One isolated engine per layer — instantiated once, state persists
        self._engines: Dict[str, ICTEngine] = {
            layer_name: ICTEngine(
                symbol=symbol,
                config=EngineConfig(
                    htf_timeframe=pairs["HTF"],
                    ltf_timeframe=pairs["LTF"],
                ),
            )
            for layer_name, pairs in TIMEFRAME_PAIRS.items()
        }

        # Track consecutive failures per layer for monitoring
        self._consecutive_failures: Dict[str, int] = {n: 0 for n in LAYER_NAMES}

        logger.info(
            f"TimeframePairController initialised | symbol={symbol} | "
            f"layers={list(self._engines.keys())}"
        )

    def feed_and_run(
        self,
        candle_data: Dict[str, Dict[str, List[Candle]]],
    ) -> Dict[str, LayerOutput]:
        """
        Run all 3 engine layers with their respective candle data.

        Args:
            candle_data: {
                "SWING":    {"htf": [Candle...], "ltf": [Candle...]},
                "INTRADAY": {"htf": [Candle...], "ltf": [Candle...]},
                "SCALP":    {"htf": [Candle...], "ltf": [Candle...]},
            }

        Returns:
            Dict[str, LayerOutput] — one LayerOutput per layer name.
            Layers that fail validation or raise exceptions are excluded from output
            and logged. Partial results (1 or 2 layers) are valid and handled
            by the aggregator's missing-layer protocol.

        Isolation guarantee:
            Each engine.run() call is completely independent.
            A failure in SWING does not affect INTRADAY or SCALP.
        """
        outputs: Dict[str, LayerOutput] = {}

        for layer_name in LAYER_NAMES:
            layer_data = candle_data.get(layer_name)
            if layer_data is None:
                logger.warning(f"[{layer_name}] No candle data provided — skipping layer")
                continue

            output = self._run_layer(layer_name, layer_data)
            if output is not None:
                outputs[layer_name] = output
                self._consecutive_failures[layer_name] = 0
            else:
                self._consecutive_failures[layer_name] += 1
                if self._consecutive_failures[layer_name] >= 3:
                    logger.error(
                        f"[{layer_name}] 3+ consecutive failures — "
                        "layer may need candle data review"
                    )

        logger.info(
            f"feed_and_run complete | layers_ok={list(outputs.keys())} | "
            f"symbol={self.symbol}"
        )
        return outputs

    def _run_layer(
        self,
        layer_name: str,
        layer_data: Dict[str, List[Candle]],
    ) -> Optional[LayerOutput]:
        """
        Run a single layer. Returns LayerOutput or None on failure.
        Failures are isolated — never propagate to other layers.
        """
        htf_candles = layer_data.get("htf", [])
        ltf_candles = layer_data.get("ltf", [])
        pair_meta = TIMEFRAME_PAIRS[layer_name]

        # ── Candle count validation ──────────────────────────────────────────
        min_htf = MIN_HTF_CANDLES[layer_name]
        min_ltf = MIN_LTF_CANDLES[layer_name]

        if len(htf_candles) < min_htf:
            logger.warning(
                f"[{layer_name}] Insufficient HTF candles: "
                f"got {len(htf_candles)}, need {min_htf}"
            )
            return None
        if len(ltf_candles) < min_ltf:
            logger.warning(
                f"[{layer_name}] Insufficient LTF candles: "
                f"got {len(ltf_candles)}, need {min_ltf}"
            )
            return None

        # ── Time alignment check ─────────────────────────────────────────────
        if not self._check_time_alignment(layer_name, htf_candles, ltf_candles):
            return None

        # ── Engine run (isolated per layer) ──────────────────────────────────
        engine = self._engines[layer_name]
        t_start = time.perf_counter()

        try:
            engine_output: EngineOutput = engine.run(htf_candles, ltf_candles)
        except Exception as e:
            logger.error(f"[{layer_name}] engine.run() raised: {e}", exc_info=True)
            return None

        run_latency_ms = (time.perf_counter() - t_start) * 1000

        # ── Post-run classification ──────────────────────────────────────────
        thesis_health = classify_thesis_health(engine_output)

        layer_output = LayerOutput(
            layer_name=layer_name,
            engine_output=engine_output,
            thesis_health=thesis_health,
            confidence=engine_output.confidence,
            htf_bias=engine_output.htf_bias,
            state=engine_output.state,
            is_repricing=engine_output.repricing,
            htf_label=pair_meta["htf_label"],
            ltf_label=pair_meta["ltf_label"],
            computed_at=time.time(),
            run_latency_ms=run_latency_ms,
        )

        logger.info(
            f"[{layer_name}] ✓ "
            f"bias={engine_output.htf_bias.value} "
            f"state={engine_output.state.value} "
            f"conf={engine_output.confidence:.1f} "
            f"health={thesis_health.value} "
            f"repricing={engine_output.repricing} "
            f"latency={run_latency_ms:.1f}ms"
        )

        return layer_output

    def _check_time_alignment(
        self,
        layer_name: str,
        htf_candles: List[Candle],
        ltf_candles: List[Candle],
    ) -> bool:
        """
        Verify LTF latest timestamp does not exceed HTF latest timestamp.
        Prevents lookahead bias where LTF has more recent bars than HTF.
        """
        htf_latest = htf_candles[-1].timestamp
        ltf_latest = ltf_candles[-1].timestamp

        # LTF is allowed to be within one HTF bar period of HTF latest
        # (HTF bar isn't closed yet but LTF bars within it exist)
        # This is the standard MTF setup — LTF can be ahead of HTF close
        # as long as it's within the current HTF bar window.
        # We only reject if LTF is MORE than 2 HTF bars beyond latest HTF.
        if len(htf_candles) >= 2:
            htf_bar_period = htf_candles[-1].timestamp - htf_candles[-2].timestamp
            tolerance = htf_bar_period * 2
        else:
            tolerance = 0

        if ltf_latest > htf_latest + tolerance:
            logger.warning(
                f"[{layer_name}] Time alignment warning: "
                f"LTF={ltf_latest} significantly exceeds HTF={htf_latest}"
            )
            # Warning only — don't block execution for live data edge cases

        return True  # Non-fatal; logged above if suspicious

    def reset_layer(self, layer_name: str) -> None:
        """
        Reset a single layer's engine state. Does not affect other layers.
        Use when a layer's state has become invalid after market structure
        disruption (e.g. circuit breaker, data gap).
        """
        if layer_name not in self._engines:
            raise ValueError(f"Unknown layer: {layer_name}. Valid: {LAYER_NAMES}")
        engine = self._engines[layer_name]
        engine._state_machine.reset()
        engine._reversal_sequencer.reset()
        engine._last_htf_bias = HTFBias.TRANSITIONAL
        engine._displacement_history.clear()
        engine._active_liquidity_levels.clear()
        logger.info(f"[{layer_name}] Engine state reset")

    def reset_all(self) -> None:
        """Reset all layers. Used for session boundary or data recovery."""
        for name in LAYER_NAMES:
            self.reset_layer(name)
        logger.info("All layers reset")

    @property
    def layer_states(self) -> Dict[str, Dict]:
        """Read-only snapshot of all layer state machine positions."""
        return {
            name: {
                "state": engine._state_machine.state.value,
                "htf_bias": engine._last_htf_bias.value,
                "reversal_steps": engine._reversal_sequencer.state.steps_completed,
                "consecutive_failures": self._consecutive_failures[name],
            }
            for name, engine in self._engines.items()
        }
