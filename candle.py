"""
core/schemas/candle.py
─────────────────────
Strict Pydantic schema for candle data contracts.
All adapters MUST produce data conforming to this schema
before it reaches the ICT Engine.

This is the firewall between external data and deterministic engine.
"""

from __future__ import annotations

from datetime import datetime
from typing import List, Optional
from pydantic import BaseModel, Field, validator, root_validator
import math


class Candle(BaseModel):
    """Single OHLCV candle with strict validation."""

    timestamp: datetime
    open: float = Field(..., gt=0, description="Open price, must be positive")
    high: float = Field(..., gt=0, description="High price, must be positive")
    low: float = Field(..., gt=0, description="Low price, must be positive")
    close: float = Field(..., gt=0, description="Close price, must be positive")
    volume: float = Field(..., ge=0, description="Volume, non-negative")
    symbol: str = Field(..., min_length=1, max_length=50)
    timeframe: str = Field(..., description="e.g. '5minute', '1hour', '1day'")

    class Config:
        frozen = True  # Immutable after construction

    @validator("high")
    def high_must_be_gte_open_close(cls, v, values):
        if "open" in values and v < values["open"]:
            raise ValueError(f"High ({v}) cannot be less than open ({values['open']})")
        return v

    @validator("low")
    def low_must_be_lte_high(cls, v, values):
        if "high" in values and v > values["high"]:
            raise ValueError(f"Low ({v}) cannot exceed high ({values['high']})")
        if "open" in values and v > values["open"]:
            raise ValueError(f"Low ({v}) cannot exceed open ({values['open']})")
        return v

    @validator("close")
    def close_within_high_low(cls, v, values):
        if "high" in values and v > values["high"]:
            raise ValueError(f"Close ({v}) cannot exceed high ({values['high']})")
        if "low" in values and v < values["low"]:
            raise ValueError(f"Close ({v}) cannot be below low ({values['low']})")
        return v

    @root_validator
    def no_nan_or_inf(cls, values):
        for field, val in values.items():
            if isinstance(val, float):
                if math.isnan(val) or math.isinf(val):
                    raise ValueError(f"Field '{field}' contains NaN or Inf")
        return values

    @property
    def body_size(self) -> float:
        return abs(self.close - self.open)

    @property
    def total_range(self) -> float:
        return self.high - self.low

    @property
    def is_bullish(self) -> bool:
        return self.close >= self.open

    @property
    def is_bearish(self) -> bool:
        return self.close < self.open

    @property
    def upper_wick(self) -> float:
        return self.high - max(self.open, self.close)

    @property
    def lower_wick(self) -> float:
        return min(self.open, self.close) - self.low


class CandleSeries(BaseModel):
    """Validated series of candles for a single symbol/timeframe."""

    candles: List[Candle]
    symbol: str
    timeframe: str
    fetched_at: datetime

    class Config:
        frozen = True

    @validator("candles")
    def candles_must_be_sorted(cls, v):
        if len(v) < 2:
            return v
        timestamps = [c.timestamp for c in v]
        if timestamps != sorted(timestamps):
            raise ValueError("Candles must be in ascending chronological order")
        return v

    @validator("candles")
    def no_duplicate_timestamps(cls, v):
        timestamps = [c.timestamp for c in v]
        if len(timestamps) != len(set(timestamps)):
            raise ValueError("Duplicate timestamps found in candle series")
        return v

    @validator("candles")
    def minimum_candles(cls, v):
        if len(v) < 5:
            raise ValueError(f"Need at least 5 candles, got {len(v)}")
        return v

    @property
    def latest(self) -> Candle:
        return self.candles[-1]

    @property
    def closes(self) -> List[float]:
        return [c.close for c in self.candles]

    @property
    def highs(self) -> List[float]:
        return [c.high for c in self.candles]

    @property
    def lows(self) -> List[float]:
        return [c.low for c in self.candles]


class AlignedCandleData(BaseModel):
    """
    HTF + LTF candle series with time alignment verification.
    This is the single input contract to ICTEngine.run().
    """

    htf: CandleSeries
    ltf: CandleSeries
    symbol: str
    alignment_verified: bool = False
    session_date: Optional[str] = None  # YYYY-MM-DD

    class Config:
        frozen = True

    @root_validator
    def verify_symbol_consistency(cls, values):
        htf = values.get("htf")
        ltf = values.get("ltf")
        symbol = values.get("symbol")
        if htf and ltf and symbol:
            if htf.symbol != symbol or ltf.symbol != symbol:
                raise ValueError(
                    f"Symbol mismatch: htf={htf.symbol}, ltf={ltf.symbol}, "
                    f"expected={symbol}"
                )
        return values

    @root_validator
    def ltf_must_be_within_htf_window(cls, values):
        htf = values.get("htf")
        ltf = values.get("ltf")
        if not htf or not ltf:
            return values

        htf_start = htf.candles[0].timestamp
        htf_end = htf.candles[-1].timestamp
        ltf_end = ltf.candles[-1].timestamp

        # LTF latest candle must not be beyond HTF latest candle
        if ltf_end > htf_end:
            raise ValueError(
                f"LTF data ({ltf_end}) is more recent than HTF data ({htf_end}). "
                "Possible lookahead bias."
            )

        return values

    def to_engine_input(self) -> dict:
        """Convert to dict expected by ICTEngine.run()."""
        return {
            "htf_candles": [c.dict() for c in self.htf.candles],
            "ltf_candles": [c.dict() for c in self.ltf.candles],
            "symbol": self.symbol,
            "session_date": self.session_date,
        }
