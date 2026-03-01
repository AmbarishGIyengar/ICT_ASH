# backend/core/expectation_engine.py

from dataclasses import dataclass
from typing import Optional


@dataclass
class ExpectationResult:
    objective_level: Optional[float]
    progress: float
    health: float
    weakened: bool
    failed: bool


class ExpectationEngine:
    """
    Institutional-grade structural objective tracker.

    Rules:
    - No time decay.
    - Only structural degradation.
    - Tracks progress toward external liquidity.
    - Flags weakening BEFORE failure.
    - Failure only on structural invalidation.
    """

    def evaluate(
        self,
        repricing_active: bool,
        origin_price: Optional[float],
        current_price: float,
        objective_price: Optional[float],
        last_swing_high: Optional[float],
        last_swing_low: Optional[float],
        atr_ratio: float,
        opposite_displacement: bool,
    ) -> ExpectationResult:

        # ─────────────────────────────────────────────
        # Not in repricing mode → do nothing
        # ─────────────────────────────────────────────
        if not repricing_active or origin_price is None or objective_price is None:
            return ExpectationResult(
                objective_level=None,
                progress=0.0,
                health=1.0,
                weakened=False,
                failed=False,
            )

        total_distance = abs(objective_price - origin_price)
        traveled = abs(current_price - origin_price)

        progress = 0.0
        if total_distance > 0:
            progress = min(1.0, traveled / total_distance)

        health = 1.0
        weakened = False
        failed = False

        # ─────────────────────────────────────────────
        # Structural Weakening Logic
        # ─────────────────────────────────────────────

        # 1️⃣ Weak progress (<60%)
        if progress < 0.6:
            health -= 0.2

        # 2️⃣ Lower high / higher low formation
        if last_swing_high and current_price < last_swing_high and progress < 0.6:
            health -= 0.2
            weakened = True

        if last_swing_low and current_price > last_swing_low and progress < 0.6:
            health -= 0.2
            weakened = True

        # 3️⃣ Momentum contraction
        if atr_ratio < 0.7:
            health -= 0.2
            weakened = True

        # 4️⃣ Opposite displacement appears
        if opposite_displacement:
            health -= 0.3
            weakened = True

        # ─────────────────────────────────────────────
        # Hard Structural Failure
        # ─────────────────────────────────────────────

        if progress < 0.4 and opposite_displacement:
            failed = True
            health = 0.0

        health = max(0.0, min(1.0, health))

        return ExpectationResult(
            objective_level=objective_price,
            progress=round(progress, 4),
            health=round(health, 4),
            weakened=weakened,
            failed=failed,
        )