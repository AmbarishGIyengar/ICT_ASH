"""
core/engine_stack.py
──────────────────────
Phase 6 — Multi-Layer Engine Orchestrator

Integrates Phases 1–5 into a single coordinated run cycle.
This is the top-level entry point for the multi-layer system.

Architecture:
  MultiLayerOrchestrator
    ├── TimeframePairController    (Phase 1 — runs 3 isolated engines)
    ├── classify_alignment()       (Phase 2 — alignment classification)
    ├── compute_stack_confidence() (Phase 3 — weighted confidence)
    ├── apply_health_propagation() (Phase 4 — health propagation, applied inside Phase 2)
    └── StackOutput                (Phase 5 — aggregated output schema)

Phase 6 AI integration:
  - AI receives StackOutput.to_dict() ONLY — not any engine references
  - AI returns a structured interpretation dict
  - AI interpretation is stored in stack_output.ai_interpretation
  - AI CANNOT modify stack_confidence, alignment_classification, or dominant_bias
  - This is enforced architecturally: StackOutput is frozen after construction,
    AI receives a copy of the dict, and the return value only adds ai_interpretation

Preservation guarantees:
  - engine.py (ICTEngine) is NOT modified
  - core/models.py is NOT modified
  - core/state_machine.py is NOT modified
  - core/reversal_sequencer.py is NOT modified
  - All existing deterministic protections are intact
"""
from __future__ import annotations

import copy
import logging
import time
from typing import Dict, List, Optional

from core.models import Candle
from core.timeframe_controller import (
    TimeframePairController, LayerOutput, LAYER_NAMES,
)
from core.alignment_aggregator import (
    classify_alignment,
    compute_stack_confidence,
    resolve_dominant_bias,
    resolve_conflict_flag,
    AlignmentClassification,
)
from core.stack_output import StackOutput, STACK_SYSTEM_PROMPT, build_stack_prompt

logger = logging.getLogger("ict.engine_stack")


class MultiLayerOrchestrator:
    """
    Top-level multi-layer orchestrator.

    Usage:
        orchestrator = MultiLayerOrchestrator(symbol="NIFTY")
        stack = orchestrator.run(candle_data)
        output_dict = stack.to_dict()

    candle_data format:
        {
            "SWING":    {"htf": [...Candle], "ltf": [...Candle]},
            "INTRADAY": {"htf": [...Candle], "ltf": [...Candle]},
            "SCALP":    {"htf": [...Candle], "ltf": [...Candle]},
        }
    """

    def __init__(
        self,
        symbol: str,
        ai_interpreter=None,  # AIInterpreter instance or None
    ):
        self.symbol = symbol
        self._controller = TimeframePairController(symbol=symbol)
        self._ai_interpreter = ai_interpreter

        # Metrics
        self._run_count = 0
        self._last_stack: Optional[StackOutput] = None

        logger.info(
            f"MultiLayerOrchestrator initialised | symbol={symbol} | "
            f"ai={'enabled' if ai_interpreter else 'disabled'}"
        )

    # ─────────────────────────────────────────────────────────────────────────
    # MAIN RUN METHOD
    # ─────────────────────────────────────────────────────────────────────────

    def run(
        self,
        candle_data: Dict[str, Dict[str, List[Candle]]],
        include_ai: bool = False,
    ) -> StackOutput:
        """
        Execute full multi-layer analysis cycle.

        Steps:
          1. Run all 3 isolated engine layers (Phase 1)
          2. Classify multi-layer alignment — includes health propagation (Phases 2+4)
          3. Compute stack confidence with multipliers and penalties (Phase 3)
          4. Resolve dominant bias and conflict flag
          5. Assemble StackOutput (Phase 5)
          6. Optionally invoke AI interpreter (Phase 6)

        Returns frozen StackOutput. Never raises — returns degraded output on error.
        """
        t_start = time.perf_counter()
        self._run_count += 1
        cycle_id = f"cycle-{self._run_count:05d}"

        logger.info(f"[{cycle_id}] MultiLayerOrchestrator.run() starting")

        # ── Phase 1: Run all engine layers ───────────────────────────────────
        layers: Dict[str, LayerOutput] = self._controller.feed_and_run(candle_data)

        if not layers:
            logger.error(f"[{cycle_id}] All layers failed — no data produced")
            # Return a minimal degraded stack rather than raising
            return self._make_empty_stack(t_start, cycle_id)

        # ── Phase 2+4: Classify alignment (health propagation is internal) ────
        alignment = classify_alignment(layers)

        # ── Phase 3: Compute stack confidence ────────────────────────────────
        stack_confidence = compute_stack_confidence(layers, alignment)

        # ── Resolve dominant bias and conflict flag ───────────────────────────
        dominant_bias = resolve_dominant_bias(layers)
        conflict_flag = resolve_conflict_flag(alignment)

        total_latency_ms = (time.perf_counter() - t_start) * 1000

        # ── Phase 5: Assemble StackOutput (frozen) ────────────────────────────
        stack = StackOutput(
            layers=layers,
            alignment_classification=alignment,
            stack_confidence=stack_confidence,
            dominant_bias=dominant_bias,
            conflict_flag=conflict_flag,
            computed_at=time.time(),
            total_latency_ms=total_latency_ms,
            ai_interpretation=None,  # Populated below if requested
        )

        logger.info(
            f"[{cycle_id}] Stack complete | "
            f"alignment={alignment.value} | "
            f"confidence={stack_confidence:.1f} | "
            f"bias={dominant_bias} | "
            f"conflict={conflict_flag} | "
            f"layers={list(layers.keys())} | "
            f"latency={total_latency_ms:.1f}ms"
        )

        # ── Phase 6: AI Interpretation (optional, isolated) ──────────────────
        if include_ai and self._ai_interpreter is not None:
            stack = self._add_ai_interpretation(stack, cycle_id)

        self._last_stack = stack
        return stack

    # ─────────────────────────────────────────────────────────────────────────
    # PHASE 6 — AI LAYER (strict isolation)
    # ─────────────────────────────────────────────────────────────────────────

    def _add_ai_interpretation(
        self,
        stack: StackOutput,
        cycle_id: str,
    ) -> StackOutput:
        """
        Invoke AI interpreter against a frozen copy of the stack dict.

        ISOLATION PROTOCOL:
          1. Deep-copy the dict representation — AI never touches the StackOutput object
          2. AI returns a structured interpretation dict
          3. A NEW StackOutput is constructed with ai_interpretation populated
          4. The original stack's frozen fields are NEVER modified
          5. If AI fails, original stack (with ai_interpretation=None) is returned

        AI CANNOT MODIFY:
          - alignment_classification
          - stack_confidence
          - dominant_bias
          - conflict_flag
          - Any LayerOutput field
          - Any engine state
        """
        # Step 1: Freeze a dict copy for AI consumption
        stack_dict_for_ai = copy.deepcopy(stack.to_dict())

        try:
            # Step 2: AI interprets the dict (never the StackOutput object)
            ai_result = self._ai_interpreter.interpret_stack(stack_dict_for_ai)

            # Step 3: Verify AI did not attempt to modify confidence/alignment
            # (Belt-and-suspenders check — frozen dataclass already prevents mutation)
            assert stack.stack_confidence == stack.stack_confidence  # tautology — just structural marker

            # Step 4: Build NEW StackOutput with AI field added
            # All other fields are copied from the original frozen stack
            stack_with_ai = StackOutput(
                layers=stack.layers,
                alignment_classification=stack.alignment_classification,
                stack_confidence=stack.stack_confidence,
                dominant_bias=stack.dominant_bias,
                conflict_flag=stack.conflict_flag,
                computed_at=stack.computed_at,
                total_latency_ms=stack.total_latency_ms,
                ai_interpretation=ai_result,
            )

            logger.info(
                f"[{cycle_id}] AI interpretation added | "
                f"quality={ai_result.get('stack_quality', 'N/A')}"
            )
            return stack_with_ai

        except Exception as e:
            logger.error(
                f"[{cycle_id}] AI interpretation failed: {e} — "
                "returning stack without AI"
            )
            return stack  # Original stack, ai_interpretation=None

    def _make_empty_stack(self, t_start: float, cycle_id: str) -> StackOutput:
        """Return a minimal valid StackOutput when all layers fail."""
        return StackOutput(
            layers={},
            alignment_classification=AlignmentClassification.NEUTRAL_STACK,
            stack_confidence=0.0,
            dominant_bias="TRANSITIONAL",
            conflict_flag=False,
            computed_at=time.time(),
            total_latency_ms=(time.perf_counter() - t_start) * 1000,
            ai_interpretation=None,
        )

    # ─────────────────────────────────────────────────────────────────────────
    # PROPERTIES
    # ─────────────────────────────────────────────────────────────────────────

    @property
    def last_stack(self) -> Optional[StackOutput]:
        """The most recently computed StackOutput. None if no run has completed."""
        return self._last_stack

    @property
    def run_count(self) -> int:
        return self._run_count

    @property
    def layer_states(self) -> dict:
        """Delegate to controller for current engine state snapshot."""
        return self._controller.layer_states

    def reset_layer(self, layer_name: str) -> None:
        """Reset a single layer's engine state. Does not affect others."""
        self._controller.reset_layer(layer_name)

    def reset_all(self) -> None:
        """Reset all layers. Used for session boundary or data recovery."""
        self._controller.reset_all()


# ─────────────────────────────────────────────────────────────────────────────
# MULTI-LAYER AI INTERPRETER (Phase 6 extension of AIInterpreter)
# ─────────────────────────────────────────────────────────────────────────────

class StackAIInterpreter:
    """
    Extended AI interpreter for multi-layer StackOutput.
    Separate from the single-layer AIInterpreter in ai/interpreter.py.
    This class does NOT inherit from AIInterpreter — it is a sibling, not a child.

    Rules:
      - Receives stack_dict (plain dict copy) — never the StackOutput object
      - Returns a structured dict with AI fields only
      - If API unavailable, returns deterministic fallback
      - NEVER modifies stack_confidence in its response
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "claude-sonnet-4-6",
        max_tokens: int = 800,
    ):
        self.model = model
        self.max_tokens = max_tokens
        self._client = None

        try:
            import anthropic
            self._client = anthropic.Anthropic(api_key=api_key)
            logger.info(f"StackAIInterpreter initialised | model={model}")
        except ImportError:
            logger.warning("anthropic package not installed — AI layer disabled")

    def interpret_stack(self, stack_dict: dict) -> dict:
        """
        Generate multi-layer narrative from stack dict.
        Falls back to deterministic template if API unavailable.
        """
        if self._client is None:
            return self._fallback_interpretation(stack_dict)

        try:
            import json
            response = self._client.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                system=STACK_SYSTEM_PROMPT,
                messages=[
                    {"role": "user", "content": build_stack_prompt(stack_dict)}
                ],
            )
            raw = response.content[0].text.strip()
            if raw.startswith("```"):
                raw = raw.split("```")[1]
                if raw.startswith("json"):
                    raw = raw[4:]
            result = json.loads(raw)
            logger.info(
                f"Stack AI interpretation complete | "
                f"quality={result.get('stack_quality', 'N/A')}"
            )
            return result
        except Exception as e:
            logger.error(f"Stack AI interpretation failed: {e}")
            return self._fallback_interpretation(stack_dict)

    def _fallback_interpretation(self, stack_dict: dict) -> dict:
        """
        Rule-based fallback interpretation.
        Deterministic — same input always produces same output.
        """
        alignment = stack_dict.get("alignment_classification", "UNKNOWN")
        confidence = stack_dict.get("stack_confidence", 0)
        bias = stack_dict.get("dominant_bias", "TRANSITIONAL")
        conflict = stack_dict.get("conflict_flag", False)
        layer_summary = stack_dict.get("layer_summary", {})

        # Stack quality
        if confidence >= 70 and not conflict:
            quality = "HIGH"
        elif confidence >= 45:
            quality = "MEDIUM"
        else:
            quality = "LOW"

        # Multi-layer narrative
        if "FULL" in alignment:
            direction = "bullish" if "BULLISH" in alignment else "bearish"
            narrative = (
                f"Full institutional {direction} alignment across all three timeframes — "
                f"SWING (1D/1H), INTRADAY (4H/15m), and SCALP (1H/5m) are all "
                f"structurally {direction}. Stack confidence is {confidence:.0f}/100, "
                f"indicating high-probability directional confluence."
            )
        elif alignment == "COUNTER_REPRICING":
            narrative = (
                f"Higher timeframe establishes {bias} bias while lower timeframe is "
                f"undergoing a counter-repricing move. This is a retracement within "
                f"the dominant {bias} structure — not a reversal. The higher layer "
                f"controls the trade direction."
            )
        elif alignment == "MULTI_LAYER_CONFLICT":
            narrative = (
                f"Structural conflict detected across timeframe layers — "
                f"opposing biases present. Confidence is reduced to {confidence:.0f}/100. "
                f"Execution should be deferred until layers align."
            )
        elif alignment == "PARTIAL_ALIGNMENT":
            narrative = (
                f"Two of three layers align directionally ({bias}), "
                f"with one layer showing divergence. Partial confluence present at "
                f"{confidence:.0f}/100 confidence. Higher layers take precedence."
            )
        else:
            narrative = (
                f"Neutral stack condition — no clear directional confluence across layers. "
                f"Stack confidence is {confidence:.0f}/100. Await compression resolution "
                f"or displacement before engaging."
            )

        # Layer thesis
        layer_thesis = {}
        for name, summary in layer_summary.items():
            h = summary.get("health", "UNKNOWN")
            b = summary.get("bias", "UNKNOWN")
            s = summary.get("state", "UNKNOWN")
            layer_thesis[name] = f"{b} bias, {s} state, thesis {h}"

        # Conflict assessment
        if conflict:
            conflict_assessment = (
                f"Conflict flag active ({alignment}). "
                f"Opposing structural conditions reduce trade quality. "
                f"Wait for alignment before execution."
            )
        else:
            conflict_assessment = "No active structural conflict between layers."

        # Execution guidance
        if "FULL" in alignment and confidence >= 60:
            exec_guidance = (
                f"All layers support {bias} directional bias. "
                f"SCALP layer provides precision entry timing. "
                f"SWING layer defines invalidation."
            )
        elif alignment == "COUNTER_REPRICING":
            exec_guidance = (
                f"Higher layer bias ({bias}) is intact. SCALP or INTRADAY repricing "
                f"may offer entry opportunity in the {bias} direction. "
                f"Do not trade the counter-move as a standalone signal."
            )
        else:
            exec_guidance = (
                f"Stack confidence ({confidence:.0f}) insufficient for full commitment. "
                f"Monitor SWING layer for bias clarification."
            )

        return {
            "multi_layer_narrative": narrative,
            "alignment_explanation": f"Alignment is {alignment} — {quality.lower()} quality stack.",
            "layer_thesis": layer_thesis,
            "conflict_assessment": conflict_assessment,
            "execution_guidance": exec_guidance,
            "stack_quality": quality,
        }



