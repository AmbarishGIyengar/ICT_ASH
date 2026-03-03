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
from pydantic import BaseModel, Field, field_validator, model_validator, ConfigDict
import math


class Candle(BaseModel):
    """Single OHLCV candle with strict validation."""

    model_config = ConfigDict(frozen=True)

    timestamp: datetime
    open: float = Field(..., gt=0, description="Open price, must be positive")
    high: float = Field(..., gt=0, description="High price, must be positive")
    low: float = Field(..., gt=0, description="Low price, must be positive")
    close: float = Field(..., gt=0, description="Close price, must be positive")
    volume: float = Field(..., ge=0, description="Volume, non-negative")
    symbol: str = Field(..., min_length=1, max_length=50)
    timeframe: str = Field(..., description="e.g. '5minute', '1hour', '1day'")

    @model_validator(mode="before")
    @classmethod
    def no_nan_or_inf(cls, values):
        for key, val in values.items():
            if isinstance(val, float):
                if math.isnan(val) or math.isinf(val):
                    raise ValueError(f"Field '{key}' contains NaN or Inf")
        return values

    @field_validator("high")
    @classmethod
    def high_must_be_gte_open(cls, v, info):
        if "open" in info.data and v < info.data["open"]:
            raise ValueError(f"High ({v}) cannot be less than open ({info.data['open']})")
        return v

    @field_validator("low")
    @classmethod
    def low_must_be_lte_high_and_open(cls, v, info):
        if "high" in info.data and v > info.data["high"]:
            raise ValueError(f"Low ({v}) cannot exceed high ({info.data['high']})")
        if "open" in info.data and v > info.data["open"]:
            raise ValueError(f"Low ({v}) cannot exceed open ({info.data['open']})")
        return v

    @field_validator("close")
    @classmethod
    def close_within_high_low(cls, v, info):
        if "high" in info.data and v > info.data["high"]:
            raise ValueError(f"Close ({v}) cannot exceed high ({info.data['high']})")
        if "low" in info.data and v < info.data["low"]:
            raise ValueError(f"Close ({v}) cannot be below low ({info.data['low']})")
        return v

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

    model_config = ConfigDict(frozen=True)

    candles: List[Candle]
    symbol: str
    timeframe: str
    fetched_at: datetime

    @field_validator("candles")
    @classmethod
    def candles_must_be_sorted(cls, v):
        if len(v) < 2:
            return v
        timestamps = [c.timestamp for c in v]
        if timestamps != sorted(timestamps):
            raise ValueError("Candles must be in ascending chronological order")
        return v

    @field_validator("candles")
    @classmethod
    def no_duplicate_timestamps(cls, v):
        timestamps = [c.timestamp for c in v]
        if len(timestamps) != len(set(timestamps)):
            raise ValueError("Duplicate timestamps found in candle series")
        return v

    @field_validator("candles")
    @classmethod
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

    model_config = ConfigDict(frozen=True)

    htf: CandleSeries
    ltf: CandleSeries
    symbol: str
    alignment_verified: bool = False
    session_date: Optional[str] = None  # YYYY-MM-DD

    @model_validator(mode="after")
    def verify_symbol_consistency(self) -> "AlignedCandleData":
        if self.htf.symbol != self.symbol or self.ltf.symbol != self.symbol:
            raise ValueError(
                f"Symbol mismatch: htf={self.htf.symbol}, ltf={self.ltf.symbol}, "
                f"expected={self.symbol}"
            )
        return self

    @model_validator(mode="after")
    def no_htf_lookahead(self) -> "AlignedCandleData":
        htf_end = self.htf.candles[-1].timestamp
        ltf_end = self.ltf.candles[-1].timestamp

        # In live trading, LTF is always more recent than HTF (the HTF bar hasn't
        # closed yet). The real lookahead concern is the opposite: HTF data should
        # never be more recent than LTF data, which would mean we're using future
        # macro information to trade on current micro bars.
        if htf_end > ltf_end:
            raise ValueError(
                f"HTF data ({htf_end}) is more recent than LTF data ({ltf_end}). "
                "Lookahead bias: HTF must not contain bars beyond the LTF window."
            )

        return self

    def to_engine_input(self) -> dict:
        """Convert to dict expected by ICTEngine.run()."""
        return {
            "htf_candles": [c.model_dump() for c in self.htf.candles],
            "ltf_candles": [c.model_dump() for c in self.ltf.candles],
            "symbol": self.symbol,
            "session_date": self.session_date,
        }
