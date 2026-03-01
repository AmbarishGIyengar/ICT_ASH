"""
ICT Engine — AI Interpretation Layer (Part 6)

Rules:
  - LLM receives structured engine output ONLY (no raw candles)
  - LLM provides: narrative, trade bias, invalidation logic, risk classification
  - LLM NEVER overrides deterministic state machine outputs
  - Prompt is fully deterministic template — AI layer is purely interpretive

Uses Anthropic Claude API.
"""
from __future__ import annotations
import json
import logging
from typing import Optional

logger = logging.getLogger("ict.ai_layer")


# ─────────────────────────────────────────────
# PROMPT TEMPLATE
# ─────────────────────────────────────────────

SYSTEM_PROMPT = """You are an institutional ICT (Inner Circle Trader) market analyst.
You receive deterministic structured JSON output from a rule-based trading engine.
Your role is PURELY INTERPRETIVE — you do NOT detect structure, you do NOT override signals.

Your output must strictly follow this JSON schema:
{
  "narrative": "2-3 sentence plain-English explanation of current market context",
  "trade_bias": "Clear directional bias and why",
  "setup_quality": "HIGH | MEDIUM | LOW",
  "invalidation_logic": "Specific price level and condition that invalidates the signal",
  "risk_classification": "FAVORABLE | NEUTRAL | ELEVATED | AVOID",
  "key_observations": ["observation 1", "observation 2", "observation 3"]
}

Rules:
1. Do not reference raw price action or candles
2. Interpret only what the engine has provided
3. If CONFIDENCE < 40, recommend caution in risk_classification
4. If REPRICING = true, explicitly note this is NOT a reversal
5. Distinguish MSS from CISD in your narrative when relevant
6. Keep narrative institutional and concise — no retail buzzwords

Respond ONLY with valid JSON. No markdown fences."""


def build_user_prompt(engine_output: dict) -> str:
    return f"""Analyze this market engine output and provide your interpretation:

{json.dumps(engine_output, indent=2)}

Respond with JSON only."""


# ─────────────────────────────────────────────
# AI INTERPRETER
# ─────────────────────────────────────────────

class AIInterpreter:
    """
    Wraps Claude API for structured interpretation of engine output.
    Does NOT touch the deterministic engine — reads output only.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "claude-opus-4-6",
        max_tokens: int = 600,
    ):
        self.model = model
        self.max_tokens = max_tokens
        self._client = None

        try:
            import anthropic
            self._client = anthropic.Anthropic(api_key=api_key)
            logger.info(f"AI Interpreter initialized | model={model}")
        except ImportError:
            logger.warning("anthropic package not installed — AI layer disabled")

    def interpret(self, engine_output: dict) -> dict:
        """
        Takes deterministic engine output dict and returns AI interpretation.
        Falls back to rule-based template if API unavailable.
        """
        if self._client is None:
            return self._fallback_interpretation(engine_output)

        try:
            response = self._client.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                system=SYSTEM_PROMPT,
                messages=[
                    {"role": "user", "content": build_user_prompt(engine_output)}
                ],
            )
            raw = response.content[0].text.strip()
            # Strip markdown fences if present
            if raw.startswith("```"):
                raw = raw.split("```")[1]
                if raw.startswith("json"):
                    raw = raw[4:]
            interpretation = json.loads(raw)
            logger.info(f"AI interpretation complete | setup_quality={interpretation.get('setup_quality')}")
            return interpretation

        except Exception as e:
            logger.error(f"AI interpretation failed: {e}")
            return self._fallback_interpretation(engine_output)

    def _fallback_interpretation(self, output: dict) -> dict:
        """
        Deterministic fallback when AI API is unavailable.
        Generates a rule-based interpretation from engine output.
        """
        confidence = output.get("CONFIDENCE", 0)
        state = output.get("STATE", "UNKNOWN")
        bias = output.get("HTF_BIAS", "UNKNOWN")
        signal = output.get("SIGNAL", "FLAT")
        repricing = output.get("REPRICING", False)
        sweep = output.get("SWEEP", False)

        # Risk classification
        if confidence >= 70:
            risk_class = "FAVORABLE"
        elif confidence >= 50:
            risk_class = "NEUTRAL"
        elif confidence >= 35:
            risk_class = "ELEVATED"
        else:
            risk_class = "AVOID"

        # Setup quality
        if confidence >= 75:
            quality = "HIGH"
        elif confidence >= 50:
            quality = "MEDIUM"
        else:
            quality = "LOW"

        # Narrative
        if repricing:
            narrative = (
                f"Price is undergoing a REPRICING phase within a {bias} HTF structure. "
                f"This is NOT a reversal — HTF protected swings remain intact. "
                f"LTF displacement opposing bias is classified as a retracement to fill inefficiency."
            )
        else:
            sweep_note = "External liquidity has been swept, " if sweep else ""
            narrative = (
                f"{sweep_note}market is in {state} state with {bias} HTF bias. "
                f"Engine confidence is {confidence:.0f}/100. "
                f"Signal direction is {signal}."
            )

        # Invalidation
        sl = output.get("STOP_LOSS", 0)
        invalidation = (
            f"Signal is invalidated if price closes beyond stop loss at {sl}. "
            f"A close beyond the protected swing would also negate the current HTF bias."
        )

        return {
            "narrative": narrative,
            "trade_bias": f"{signal} aligned with {bias} HTF bias",
            "setup_quality": quality,
            "invalidation_logic": invalidation,
            "risk_classification": risk_class,
            "key_observations": [
                f"HTF Bias: {bias}",
                f"Market State: {state}",
                f"Confidence Score: {confidence:.0f}/100",
            ],
        }
