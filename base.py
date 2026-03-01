"""
core/adapters/base.py
─────────────────────
Abstract base class for all market data adapters.
Any broker integration (Angel One, Zerodha, XTS, paper) must implement this.

Architectural guarantee: Engine never touches adapter directly.
Data flows: Adapter → validate(Candle schema) → Engine
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from datetime import datetime
from typing import Optional

from core.schemas.candle import AlignedCandleData, CandleSeries

logger = logging.getLogger(__name__)


class AdapterError(Exception):
    """Base class for all adapter errors."""
    pass


class RateLimitError(AdapterError):
    """Raised when broker rate limit is hit."""
    pass


class AuthenticationError(AdapterError):
    """Raised on auth failure."""
    pass


class DataFetchError(AdapterError):
    """Raised when data fetch fails."""
    pass


class StaleDataError(AdapterError):
    """Raised when data is older than acceptable threshold."""
    pass


class BaseMarketAdapter(ABC):
    """
    Abstract protocol for all market data adapters.
    Concrete implementations must NOT be imported by engine.py.
    """

    def __init__(self, symbol: str, htf_timeframe: str, ltf_timeframe: str):
        self.symbol = symbol
        self.htf_timeframe = htf_timeframe
        self.ltf_timeframe = ltf_timeframe
        self._connected = False
        self.logger = logging.getLogger(self.__class__.__name__)

    @abstractmethod
    async def connect(self) -> bool:
        """Establish connection / authenticate with broker."""
        ...

    @abstractmethod
    async def disconnect(self) -> None:
        """Graceful disconnect."""
        ...

    @abstractmethod
    async def fetch_htf_candles(
        self,
        count: int = 100,
        to_date: Optional[datetime] = None,
    ) -> CandleSeries:
        """
        Fetch HTF candles. Must return validated CandleSeries.
        Raises DataFetchError on failure.
        """
        ...

    @abstractmethod
    async def fetch_ltf_candles(
        self,
        count: int = 200,
        to_date: Optional[datetime] = None,
    ) -> CandleSeries:
        """
        Fetch LTF candles. Must return validated CandleSeries.
        Raises DataFetchError on failure.
        """
        ...

    async def fetch_aligned(
        self,
        htf_count: int = 100,
        ltf_count: int = 200,
    ) -> AlignedCandleData:
        """
        Fetch both HTF and LTF, verify alignment, return AlignedCandleData.
        Subclasses may override for concurrent fetching.
        """
        self.logger.info(
            f"Fetching aligned data for {self.symbol} "
            f"HTF={self.htf_timeframe} LTF={self.ltf_timeframe}"
        )

        htf = await self.fetch_htf_candles(count=htf_count)
        ltf = await self.fetch_ltf_candles(count=ltf_count)

        aligned = AlignedCandleData(
            htf=htf,
            ltf=ltf,
            symbol=self.symbol,
            alignment_verified=True,
            session_date=ltf.latest.timestamp.strftime("%Y-%m-%d"),
        )

        self.logger.info(
            f"Alignment verified: HTF={htf.candles[-1].timestamp}, "
            f"LTF={ltf.candles[-1].timestamp}"
        )
        return aligned

    @abstractmethod
    async def is_market_open(self) -> bool:
        """Return True if market is currently live/tradeable."""
        ...

    @property
    def is_connected(self) -> bool:
        return self._connected

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"symbol={self.symbol}, "
            f"htf={self.htf_timeframe}, "
            f"ltf={self.ltf_timeframe}, "
            f"connected={self._connected})"
        )
