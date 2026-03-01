"""
ICT Engine — Angel One SmartAPI Data Adapter

Fetches OHLCV candle data via SmartAPI and converts to engine Candle format.
Supports multi-timeframe fetching.

Angel One SmartAPI docs: https://smartapi.angelbroking.com/docs
"""
from __future__ import annotations
from typing import List, Optional, Dict
from datetime import datetime, timedelta
import logging
import time

from core.models import Candle, Timeframe

logger = logging.getLogger("ict.adapter.angelone")


# ─────────────────────────────────────────────
# TIMEFRAME MAPPING
# ─────────────────────────────────────────────

ANGELONE_TF_MAP: Dict[Timeframe, str] = {
    Timeframe.M1:  "ONE_MINUTE",
    Timeframe.M5:  "FIVE_MINUTE",
    Timeframe.M15: "FIFTEEN_MINUTE",
    Timeframe.M30: "THIRTY_MINUTE",
    Timeframe.H1:  "ONE_HOUR",
    Timeframe.H4:  "FOUR_HOUR",
    Timeframe.D1:  "ONE_DAY",
    Timeframe.W1:  "ONE_WEEK",
}

# Max candle fetch limits per Angel One API
ANGELONE_MAX_CANDLES = 500


# ─────────────────────────────────────────────
# ANGEL ONE ADAPTER
# ─────────────────────────────────────────────

class AngelOneAdapter:
    """
    Production adapter for Angel One SmartAPI.
    Handles authentication, rate limiting, and data normalization.
    """

    def __init__(
        self,
        api_key: str,
        client_id: str,
        password: str,
        totp_token: str,
    ):
        self.api_key = api_key
        self.client_id = client_id
        self.password = password
        self.totp_token = totp_token
        self._smart_api = None
        self._session_token: Optional[str] = None
        self._last_request_time: float = 0.0
        self._rate_limit_interval: float = 0.34  # ~3 req/sec

        self._initialize()

    def _initialize(self) -> None:
        """Initialize SmartAPI connection and authenticate."""
        try:
            from SmartApi import SmartConnect
            import pyotp

            self._smart_api = SmartConnect(api_key=self.api_key)
            totp = pyotp.TOTP(self.totp_token).now()
            session = self._smart_api.generateSession(
                self.client_id, self.password, totp
            )
            if session.get("status"):
                self._session_token = session["data"]["jwtToken"]
                logger.info(f"Angel One session established | client={self.client_id}")
            else:
                raise ConnectionError(f"SmartAPI auth failed: {session.get('message')}")

        except ImportError:
            logger.warning(
                "SmartApi package not installed. "
                "Install with: pip install smartapi-python pyotp"
            )
        except Exception as e:
            logger.error(f"Angel One initialization failed: {e}")
            raise

    def _rate_limit(self) -> None:
        """Enforce rate limiting between API calls."""
        elapsed = time.time() - self._last_request_time
        if elapsed < self._rate_limit_interval:
            time.sleep(self._rate_limit_interval - elapsed)
        self._last_request_time = time.time()

    def fetch_candles(
        self,
        symbol_token: str,
        exchange: str,
        timeframe: Timeframe,
        from_date: datetime,
        to_date: datetime,
    ) -> List[Candle]:
        """
        Fetch historical OHLCV data from Angel One SmartAPI.

        Args:
            symbol_token: Angel One token ID (e.g., "99926000" for NIFTY 50)
            exchange:     "NSE" | "BSE" | "NFO" | "MCX"
            timeframe:    Engine Timeframe enum
            from_date:    Start datetime
            to_date:      End datetime

        Returns:
            List of Candle objects sorted chronologically.
        """
        if self._smart_api is None:
            raise RuntimeError("SmartAPI not initialized")

        tf_str = ANGELONE_TF_MAP.get(timeframe)
        if tf_str is None:
            raise ValueError(f"Unsupported timeframe: {timeframe}")

        self._rate_limit()

        params = {
            "exchange": exchange,
            "symboltoken": symbol_token,
            "interval": tf_str,
            "fromdate": from_date.strftime("%Y-%m-%d %H:%M"),
            "todate": to_date.strftime("%Y-%m-%d %H:%M"),
        }

        try:
            response = self._smart_api.getCandleData(params)
            if not response.get("status"):
                raise RuntimeError(f"SmartAPI candle error: {response.get('message')}")

            raw_candles = response.get("data", [])
            candles = self._parse_candles(raw_candles, timeframe)
            logger.info(
                f"Fetched {len(candles)} candles | {exchange}:{symbol_token} "
                f"| tf={timeframe.value} | {from_date.date()} → {to_date.date()}"
            )
            return candles

        except Exception as e:
            logger.error(f"Candle fetch failed: {e}")
            raise

    def _parse_candles(
        self,
        raw: list,
        timeframe: Timeframe,
    ) -> List[Candle]:
        """
        Convert SmartAPI response format to engine Candle objects.
        SmartAPI format: [timestamp_str, open, high, low, close, volume]
        """
        candles: List[Candle] = []
        for row in raw:
            try:
                ts_str, o, h, l, c, v = row
                # Parse ISO timestamp → epoch ms
                dt = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
                epoch_ms = int(dt.timestamp() * 1000)
                candles.append(Candle(
                    timestamp=epoch_ms,
                    open=float(o),
                    high=float(h),
                    low=float(l),
                    close=float(c),
                    volume=float(v),
                    timeframe=timeframe,
                ))
            except Exception as e:
                logger.warning(f"Skipping malformed candle row {row}: {e}")

        return sorted(candles, key=lambda c: c.timestamp)

    def fetch_multi_timeframe(
        self,
        symbol_token: str,
        exchange: str,
        timeframes: List[Timeframe],
        lookback_days: int = 30,
    ) -> Dict[Timeframe, List[Candle]]:
        """
        Fetch multiple timeframes for multi-timeframe analysis.
        Returns dict keyed by Timeframe.
        """
        result: Dict[Timeframe, List[Candle]] = {}
        to_date = datetime.now()

        for tf in timeframes:
            from_date = to_date - timedelta(days=lookback_days)
            candles = self.fetch_candles(
                symbol_token=symbol_token,
                exchange=exchange,
                timeframe=tf,
                from_date=from_date,
                to_date=to_date,
            )
            result[tf] = candles
            logger.info(f"MTF fetch complete | tf={tf.value} | bars={len(candles)}")

        return result


# ─────────────────────────────────────────────
# CSV / BACKTEST ADAPTER (no broker dependency)
# ─────────────────────────────────────────────

class CSVAdapter:
    """
    Reads OHLCV data from CSV for backtesting.
    Expected columns: timestamp, open, high, low, close, volume
    timestamp: Unix epoch ms or ISO datetime string
    """

    def load(self, filepath: str, timeframe: Timeframe) -> List[Candle]:
        import csv
        from datetime import datetime

        candles: List[Candle] = []
        with open(filepath, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    ts_raw = row["timestamp"]
                    # Support both epoch ms and ISO datetime
                    if ts_raw.isdigit():
                        ts = int(ts_raw)
                    else:
                        dt = datetime.fromisoformat(ts_raw)
                        ts = int(dt.timestamp() * 1000)

                    candles.append(Candle(
                        timestamp=ts,
                        open=float(row["open"]),
                        high=float(row["high"]),
                        low=float(row["low"]),
                        close=float(row["close"]),
                        volume=float(row.get("volume", 0)),
                        timeframe=timeframe,
                    ))
                except Exception as e:
                    logger.warning(f"Skipping row: {e}")

        candles.sort(key=lambda c: c.timestamp)
        logger.info(f"CSV loaded: {len(candles)} candles from {filepath}")
        return candles
