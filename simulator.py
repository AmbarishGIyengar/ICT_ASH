"""
ICT Engine — Backtesting & Performance Analytics

Processes a sequence of EngineOutputs and computes:
  - Win rate, expectancy, profit factor
  - Max drawdown, Sharpe ratio (simplified)
  - State-wise performance breakdown
  - Confidence calibration (confidence vs actual win rate)
"""
from __future__ import annotations
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field
import logging
import json

from core.models import (
    EngineOutput, SignalDirection, MarketState, RiskRegime,
)

logger = logging.getLogger("ict.backtest")


# ─────────────────────────────────────────────
# TRADE RECORD
# ─────────────────────────────────────────────

@dataclass
class TradeRecord:
    signal: SignalDirection
    entry: float
    stop_loss: float
    target: float
    confidence: float
    state: MarketState
    risk_regime: RiskRegime
    timestamp: int

    # Filled post-simulation
    exit_price: Optional[float] = None
    pnl_r: Optional[float] = None    # P&L in R-multiples
    outcome: Optional[str] = None    # "WIN" | "LOSS" | "SCRATCH"

    @property
    def risk_r(self) -> float:
        return abs(self.entry - self.stop_loss)

    @property
    def reward_r(self) -> float:
        return abs(self.target - self.entry)

    @property
    def rr_ratio(self) -> float:
        if self.risk_r == 0:
            return 0.0
        return self.reward_r / self.risk_r


# ─────────────────────────────────────────────
# BACKTEST SIMULATOR
# ─────────────────────────────────────────────

class BacktestSimulator:
    """
    Simulates trade outcomes from EngineOutput sequence.
    Uses entry mid-point, stop, and target for R-multiple calculation.
    Assumes immediate fill at entry mid-price.
    """

    def __init__(self, min_confidence: float = 40.0):
        self.min_confidence = min_confidence
        self.trades: List[TradeRecord] = []

    def process(self, outputs: List[EngineOutput]) -> None:
        """Convert engine outputs to trade records with simulated outcomes."""
        self.trades.clear()

        for i, out in enumerate(outputs):
            if out.signal == SignalDirection.FLAT:
                continue
            if out.confidence < self.min_confidence:
                continue

            entry_mid = (out.entry_zone[0] + out.entry_zone[1]) / 2
            record = TradeRecord(
                signal=out.signal,
                entry=entry_mid,
                stop_loss=out.stop_loss,
                target=out.target,
                confidence=out.confidence,
                state=out.state,
                risk_regime=out.risk_regime,
                timestamp=out.timestamp,
            )

            # Simulate outcome using next bars' prices (look-ahead on future outputs)
            # In a real backtest, you'd use actual future candles.
            # Here we approximate using the next output's entry zone.
            if i + 1 < len(outputs):
                next_price = (outputs[i + 1].entry_zone[0] + outputs[i + 1].entry_zone[1]) / 2
                self._simulate_outcome(record, next_price)

            self.trades.append(record)

    def _simulate_outcome(self, record: TradeRecord, next_price: float) -> None:
        risk = record.risk_r
        if risk == 0:
            record.outcome = "SCRATCH"
            record.pnl_r = 0.0
            record.exit_price = record.entry
            return

        if record.signal == SignalDirection.LONG:
            if next_price <= record.stop_loss:
                record.outcome = "LOSS"
                record.pnl_r = -1.0
                record.exit_price = record.stop_loss
            elif next_price >= record.target:
                record.outcome = "WIN"
                record.pnl_r = record.rr_ratio
                record.exit_price = record.target
            else:
                # Open — mark to market
                record.outcome = "OPEN"
                record.pnl_r = (next_price - record.entry) / risk
                record.exit_price = next_price

        elif record.signal == SignalDirection.SHORT:
            if next_price >= record.stop_loss:
                record.outcome = "LOSS"
                record.pnl_r = -1.0
                record.exit_price = record.stop_loss
            elif next_price <= record.target:
                record.outcome = "WIN"
                record.pnl_r = record.rr_ratio
                record.exit_price = record.target
            else:
                record.outcome = "OPEN"
                record.pnl_r = (record.entry - next_price) / risk
                record.exit_price = next_price

    # ─────────────────────────────────────────
    # PERFORMANCE METRICS
    # ─────────────────────────────────────────

    def compute_metrics(self) -> Dict:
        closed = [t for t in self.trades if t.outcome in ("WIN", "LOSS")]
        if not closed:
            return {"error": "No closed trades"}

        wins = [t for t in closed if t.outcome == "WIN"]
        losses = [t for t in closed if t.outcome == "LOSS"]

        win_rate = len(wins) / len(closed) * 100
        avg_win_r = sum(t.pnl_r for t in wins) / len(wins) if wins else 0
        avg_loss_r = sum(abs(t.pnl_r) for t in losses) / len(losses) if losses else 1
        total_r = sum(t.pnl_r for t in closed)
        profit_factor = (
            sum(t.pnl_r for t in wins) / abs(sum(t.pnl_r for t in losses))
            if losses and sum(t.pnl_r for t in losses) != 0 else float("inf")
        )
        expectancy = (win_rate / 100 * avg_win_r) - ((1 - win_rate / 100) * avg_loss_r)
        max_drawdown = self._max_drawdown([t.pnl_r for t in closed])

        # Confidence calibration
        conf_buckets = self._confidence_calibration(closed)

        # State breakdown
        state_perf = {}
        for state in MarketState:
            state_trades = [t for t in closed if t.state == state]
            if state_trades:
                st_wins = [t for t in state_trades if t.outcome == "WIN"]
                state_perf[state.value] = {
                    "trades": len(state_trades),
                    "win_rate": round(len(st_wins) / len(state_trades) * 100, 1),
                    "total_r": round(sum(t.pnl_r for t in state_trades), 2),
                }

        return {
            "total_trades": len(closed),
            "win_rate_pct": round(win_rate, 2),
            "avg_win_r": round(avg_win_r, 3),
            "avg_loss_r": round(avg_loss_r, 3),
            "total_r": round(total_r, 3),
            "profit_factor": round(profit_factor, 3),
            "expectancy_r": round(expectancy, 4),
            "max_drawdown_r": round(max_drawdown, 3),
            "state_performance": state_perf,
            "confidence_calibration": conf_buckets,
        }

    def _max_drawdown(self, pnl_series: List[float]) -> float:
        if not pnl_series:
            return 0.0
        equity = [0.0]
        for p in pnl_series:
            equity.append(equity[-1] + p)
        peak = equity[0]
        max_dd = 0.0
        for e in equity:
            if e > peak:
                peak = e
            dd = peak - e
            if dd > max_dd:
                max_dd = dd
        return max_dd

    def _confidence_calibration(self, trades: List[TradeRecord]) -> List[Dict]:
        buckets = [(0, 40), (40, 55), (55, 70), (70, 85), (85, 100)]
        result = []
        for lo, hi in buckets:
            bucket_trades = [t for t in trades if lo <= t.confidence < hi]
            if bucket_trades:
                wins = [t for t in bucket_trades if t.outcome == "WIN"]
                result.append({
                    "confidence_range": f"{lo}-{hi}",
                    "count": len(bucket_trades),
                    "actual_win_rate": round(len(wins) / len(bucket_trades) * 100, 1),
                })
        return result

    def to_json(self) -> str:
        return json.dumps(self.compute_metrics(), indent=2)
