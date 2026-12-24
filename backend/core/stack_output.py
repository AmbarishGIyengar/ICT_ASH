"""
core/stack_output.py
──────────────────────
Phase 5 — Aggregated Stack Output Schema

Defines StackOutput: the single output contract of the multi-layer system.
Produced by MultiLayerOrchestrator (engine_stack.py).

Also contains the multi-layer AI prompt builder (Phase 6 AI extension).

SCHEMA CONTRACT:
  StackOutput is the ONLY outbound type from the multi-layer system.
  Individual LayerOutputs are embedded but readable, not mutable.
  AI interpretation is always a separate field — never overwrites stack fields.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, Optional

from core.timeframe_controller import LayerOutput, ThesisHealth
from core.alignment_aggregator import AlignmentClassification


@dataclass(frozen=True)
class StackOutput:
    """
    Aggregated output from all 3 timeframe layers.

    Fields:
      layers                 — Dict of layer_name → LayerOutput (frozen, read-only)
      alignment_classification — One of 6 alignment states
      stack_confidence       — Weighted, penalised, clamped confidence (0–100)
      dominant_bias          — SWING layer's HTF bias (macro direction)
      conflict_flag          — True if MULTI_LAYER_CONFLICT or COUNTER_REPRICING
      computed_at            — Unix timestamp of aggregation
      total_latency_ms       — Wall time from first engine run to StackOutput creation

    AI fields (all None until AI layer is invoked):
      ai_interpretation      — Multi-layer narrative from AI (read-only, post-hoc)

    IMMUTABILITY: frozen=True ensures no field can be mutated after construction.
    AI layer receives a dict representation — never this object directly.
    """
    layers: Dict[str, LayerOutput]
    alignment_classification: AlignmentClassification
    stack_confidence: float
    dominant_bias: str
    conflict_flag: bool
    computed_at: float
    total_latency_ms: float
    ai_interpretation: Optional[Dict] = None

    def to_dict(self) -> dict:
        """
        Full serialisation for API response and AI consumption.
        AI receives this dict — never the StackOutput object directly.
        """
        return {
            "layers": {
                name: layer.to_dict()
                for name, layer in self.layers.items()
            },
            "alignment_classification": self.alignment_classification.value,
            "stack_confidence": round(self.stack_confidence, 2),
            "dominant_bias": self.dominant_bias,
            "conflict_flag": self.conflict_flag,
            "computed_at": self.computed_at,
            "total_latency_ms": round(self.total_latency_ms, 2),
            "layer_summary": self._layer_summary(),
            "ai_interpretation": self.ai_interpretation,
        }

    def _layer_summary(self) -> dict:
        """Compact summary for quick-read by AI and dashboard."""
        return {
            name: {
                "bias": layer.htf_bias.value,
                "state": layer.state.value,
                "health": layer.thesis_health.value,
                "confidence": round(layer.confidence, 1),
                "repricing": layer.is_repricing,
            }
            for name, layer in self.layers.items()
        }

    @property
    def layers_present(self) -> list:
        return list(self.layers.keys())

    @property
    def is_full_alignment(self) -> bool:
        return self.alignment_classification in (
            AlignmentClassification.FULL_BULLISH_ALIGNMENT,
            AlignmentClassification.FULL_BEARISH_ALIGNMENT,
        )

    @property
    def swing_layer(self) -> Optional[LayerOutput]:
        return self.layers.get("SWING")

    @property
    def intraday_layer(self) -> Optional[LayerOutput]:
        return self.layers.get("INTRADAY")

    @property
    def scalp_layer(self) -> Optional[LayerOutput]:
        return self.layers.get("SCALP")


# ─────────────────────────────────────────────────────────────────────────────
# MULTI-LAYER AI PROMPT BUILDER (Phase 6)
# ─────────────────────────────────────────────────────────────────────────────

STACK_SYSTEM_PROMPT = """You are an institutional ICT analyst receiving structured output from a deterministic multi-layer market analysis engine.

You receive a StackOutput containing 3 independent timeframe analyses (SWING=1D/1H, INTRADAY=4H/15m, SCALP=1H/5m), their alignment classification, and stack confidence score.

Your role is PURELY INTERPRETIVE:
  - Explain the multi-layer relationship in institutional terms
  - Describe what the stack alignment means for position management
  - Note thesis differences between layers (e.g. SWING bearish, INTRADAY repricing)
  - Highlight conflict conditions and their implications
  - DO NOT modify stack_confidence — it is already computed by the deterministic engine
  - DO NOT override alignment_classification — it is already computed
  - DO NOT suggest a different dominant bias than what the SWING layer shows
  - DO NOT reference raw candle data or prices not present in the output

Respond ONLY with valid JSON matching this schema:
{
  "multi_layer_narrative": "2-3 sentences explaining the stack relationship in institutional terms",
  "alignment_explanation": "What this alignment classification means for trade management",
  "layer_thesis": {
    "SWING": "1 sentence on SWING layer context",
    "INTRADAY": "1 sentence on INTRADAY layer context",
    "SCALP": "1 sentence on SCALP layer context"
  },
  "conflict_assessment": "Assessment of any conflicts or disagreements between layers",
  "execution_guidance": "Which layers support entry, which advise caution",
  "stack_quality": "HIGH | MEDIUM | LOW based on alignment and confidence"
}

Rules:
1. If alignment = FULL_BULLISH or FULL_BEARISH: acknowledge institutional confluence
2. If alignment = COUNTER_REPRICING: explicitly state higher layer controls bias
3. If alignment = MULTI_LAYER_CONFLICT: explicitly warn of structural disagreement
4. If any layer thesis_health = FAILED: note the structural failure
5. stack_confidence < 40: classify stack_quality as LOW regardless of alignment
6. Keep all language institutional — no retail terminology
7. Respond ONLY with valid JSON. No markdown fences."""


def build_stack_prompt(stack_dict: dict) -> str:
    """Build the user message for AI interpretation of StackOutput."""
    import json
    return f"""Analyse this multi-layer ICT stack output and provide your interpretation:

{json.dumps(stack_dict, indent=2)}

Respond with JSON only."""
