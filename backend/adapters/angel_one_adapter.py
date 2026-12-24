"""
adapters/angel_one_adapter.py
─────────────────────────────────────────────────────────────────────────────
Angel One SmartAPI live data adapter for the ICT backend engine.

Returns candle data in the exact format expected by MultiLayerOrchestrator:
    {
        "SWING":    {"htf": [...Candle], "ltf": [...Candle]},
        "INTRADAY": {"htf": [...Candle], "ltf": [...Candle]},
        "SCALP":    {"htf": [...Candle], "ltf": [...Candle]},
    }

Timeframe mapping:
    SWING    HTF → 1D  (ONE_DAY)
    SWING    LTF → 1H  (ONE_HOUR)
    INTRADAY HTF → 4H  (aggregated from 1H × 4)
    INTRADAY LTF → 15M (FIFTEEN_MINUTE)
    SCALP    HTF → 1H  (ONE_HOUR)
    SCALP    LTF → 5M  (FIVE_MINUTE)

Credentials:
    Loaded from a plain-text credentials file (key=value format) or from
    environment variables directly. File takes precedence.

    Required keys:
        ANGEL_API_KEY
        ANGEL_CLIENT_ID
        ANGEL_MPIN
        ANGEL_TOTP_SECRET

Symbol tokens (NSE index futures):
    NIFTY → 26000, BANKNIFTY → 26009, FINNIFTY → 26037, MIDCPNIFTY → 26074
"""
from __future__ import annotations

import asyncio
import logging
import os
import time
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional, Tuple

import httpx
import pyotp

from core.models import Candle, Timeframe

logger = logging.getLogger("ict.angel_one")

# ── Angel One API endpoints ───────────────────────────────────────────────────

_BASE   = "https://apiconnect.angelbroking.com"
_CANDLE = f"{_BASE}/rest/secure/angelbroking/historical/v1/getCandleData"

# ── Angel One interval codes ──────────────────────────────────────────────────

_TF_TO_ANGEL: Dict[Timeframe, str] = {
    Timeframe.M5:  "FIVE_MINUTE",
    Timeframe.M15: "FIFTEEN_MINUTE",
    Timeframe.H1:  "ONE_HOUR",
    Timeframe.D1:  "ONE_DAY",
}

# ── Symbol → token / exchange ─────────────────────────────────────────────────

_SYMBOL_TOKEN: Dict[str, str] = {
    "NIFTY":      "26000",
    "BANKNIFTY":  "26009",
    "FINNIFTY":   "26037",
    "MIDCPNIFTY": "26074",
    "SENSEX":     "1",
}
_SYMBOL_EXCHANGE: Dict[str, str] = {
    "NIFTY": "NSE", "BANKNIFTY": "NSE", "FINNIFTY": "NSE",
    "MIDCPNIFTY": "NSE", "SENSEX": "BSE",
}

# Candle counts per layer (must exceed timeframe_controller minimums)
_LAYER_COUNTS = {
    "SWING":    {"htf": 60,  "ltf": 120},   # D1 / H1
    "INTRADAY": {"htf": 70,  "ltf": 140},   # H4 (agg) / M15
    "SCALP":    {"htf": 90,  "ltf": 170},   # H1 / M5
}


# ─────────────────────────────────────────────────────────────────────────────
# CREDENTIALS LOADER
# ─────────────────────────────────────────────────────────────────────────────

def load_credentials(path: str) -> Dict[str, str]:
    """
    Parse a key=value credentials file and return a dict.
    Lines starting with # or blank are ignored. Values are stripped of whitespace.
    """
    creds: Dict[str, str] = {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                if "=" not in line:
                    continue
                key, _, value = line.partition("=")
                creds[key.strip()] = value.strip()
    except FileNotFoundError:
        logger.warning(f"Credentials file not found: {path}")
    return creds


def credentials_complete(creds: Dict[str, str]) -> bool:
    """Return True only if all four required fields are non-empty."""
    required = ("ANGEL_API_KEY", "ANGEL_CLIENT_ID", "ANGEL_MPIN", "ANGEL_TOTP_SECRET")
    return all(creds.get(k, "").strip() for k in required)


# ─────────────────────────────────────────────────────────────────────────────
# RATE LIMITER
# ─────────────────────────────────────────────────────────────────────────────

class _TokenBucket:
    """Async token bucket — Angel One limit: 10 req/s."""

    def __init__(self, rate: float = 8.0, capacity: int = 10):
        self._rate     = rate
        self._capacity = capacity
        self._tokens   = float(capacity)
        self._last     = time.monotonic()
        self._lock     = asyncio.Lock()

    async def acquire(self) -> None:
        async with self._lock:
            now     = time.monotonic()
            elapsed = now - self._last
            self._tokens = min(self._capacity, self._tokens + elapsed * self._rate)
            self._last   = now
            if self._tokens < 1:
                wait = (1 - self._tokens) / self._rate
                await asyncio.sleep(wait)
                self._tokens = 0.0
            else:
                self._tokens -= 1.0


# ─────────────────────────────────────────────────────────────────────────────
# MAIN ADAPTER
# ─────────────────────────────────────────────────────────────────────────────

class AngelOneLiveAdapter:
    """
    Fetches live OHLCV candles from Angel One SmartAPI.

    Usage:
        adapter = AngelOneLiveAdapter("NIFTY", credentials_path="angel_one_credentials.txt")
        await adapter.connect()
        candle_data = await adapter.fetch_all_layers()
        await adapter.disconnect()
    """

    MAX_RETRIES = 3

    def __init__(self, symbol: str, credentials_path: str):
        self.symbol = symbol.upper()

        # Load credentials from file, then fall back to env vars
        file_creds = load_credentials(credentials_path)
        self._api_key     = file_creds.get("ANGEL_API_KEY")    or os.environ.get("ANGEL_API_KEY", "")
        self._client_id   = file_creds.get("ANGEL_CLIENT_ID")  or os.environ.get("ANGEL_CLIENT_ID", "")
        self._mpin        = file_creds.get("ANGEL_MPIN")        or os.environ.get("ANGEL_MPIN", "")
        self._totp_secret = file_creds.get("ANGEL_TOTP_SECRET") or os.environ.get("ANGEL_TOTP_SECRET", "")

        self._jwt_token:    Optional[str]      = None
        self._token_expiry: Optional[datetime] = None
        self._client:       Optional[httpx.AsyncClient] = None
        self._rate_limiter  = _TokenBucket()

        token = _SYMBOL_TOKEN.get(self.symbol)
        if not token:
            raise ValueError(
                f"Symbol '{symbol}' not in token map. "
                f"Supported: {list(_SYMBOL_TOKEN.keys())}"
            )
        self._token    = token
        self._exchange = _SYMBOL_EXCHANGE.get(self.symbol, "NSE")

    # ── Lifecycle ──────────────────────────────────────────────────────────────

    async def connect(self) -> None:
        """
        Authenticate with Angel One using the official smartapi-python SDK.
        SmartConnect.generateSession() is synchronous, so it runs in an executor.
        """
        totp = pyotp.TOTP(self._totp_secret).now()
        api_key    = self._api_key
        client_id  = self._client_id
        mpin       = self._mpin

        loop = asyncio.get_event_loop()

        def _do_auth():
            from SmartApi import SmartConnect  # noqa: PLC0415 — lazy import
            obj = SmartConnect(api_key=api_key)
            return obj.generateSession(client_id, mpin, totp)

        session = await loop.run_in_executor(None, _do_auth)

        if not session.get("status"):
            raise ConnectionError(
                f"Angel One auth failed: {session.get('message', 'unknown')}"
            )

        self._jwt_token    = session["data"]["jwtToken"]
        self._token_expiry = datetime.now() + timedelta(hours=8)

        # Open/replace the async HTTP client used for candle data fetches
        if self._client:
            await self._client.aclose()
        self._client = httpx.AsyncClient(timeout=15.0)

        logger.info(
            f"AngelOneLiveAdapter connected | symbol={self.symbol} | "
            f"client={self._client_id[:2]}****"
        )

    async def disconnect(self) -> None:
        if self._client:
            await self._client.aclose()
            self._client = None
        logger.info("AngelOneLiveAdapter disconnected")

    async def __aenter__(self):
        await self.connect()
        return self

    async def __aexit__(self, *_):
        await self.disconnect()

    # ── Public API ─────────────────────────────────────────────────────────────

    async def fetch_all_layers(self) -> Dict[str, Dict[str, List[Candle]]]:
        """
        Fetch candles for all three engine layers concurrently.

        Returns:
            {
                "SWING":    {"htf": [...Candle], "ltf": [...Candle]},
                "INTRADAY": {"htf": [...Candle], "ltf": [...Candle]},
                "SCALP":    {"htf": [...Candle], "ltf": [...Candle]},
            }
        """
        await self._ensure_auth()

        # All fetches run concurrently
        (swing_htf, swing_ltf,
         intraday_ltf,
         scalp_htf, scalp_ltf,
         h1_for_h4) = await asyncio.gather(
            self._fetch(Timeframe.D1,  _LAYER_COUNTS["SWING"]["htf"]),     # SWING HTF
            self._fetch(Timeframe.H1,  _LAYER_COUNTS["SWING"]["ltf"]),     # SWING LTF
            self._fetch(Timeframe.M15, _LAYER_COUNTS["INTRADAY"]["ltf"]),  # INTRADAY LTF
            self._fetch(Timeframe.H1,  _LAYER_COUNTS["SCALP"]["htf"]),     # SCALP HTF
            self._fetch(Timeframe.M5,  _LAYER_COUNTS["SCALP"]["ltf"]),     # SCALP LTF
            # For INTRADAY HTF (H4): fetch 4× required H1 candles to aggregate
            self._fetch(Timeframe.H1,  _LAYER_COUNTS["INTRADAY"]["htf"] * 4),
        )

        intraday_htf = _aggregate_to_h4(h1_for_h4, _LAYER_COUNTS["INTRADAY"]["htf"])

        return {
            "SWING":    {"htf": swing_htf,    "ltf": swing_ltf},
            "INTRADAY": {"htf": intraday_htf, "ltf": intraday_ltf},
            "SCALP":    {"htf": scalp_htf,    "ltf": scalp_ltf},
        }

    # ── Internal fetch ─────────────────────────────────────────────────────────

    async def _ensure_auth(self) -> None:
        if not self._jwt_token:
            await self.connect()
            return
        if self._token_expiry and datetime.now() >= self._token_expiry:
            logger.info("Token expired — re-authenticating")
            await self.connect()

    async def _fetch(self, timeframe: Timeframe, count: int) -> List[Candle]:
        """Fetch `count` candles for the given timeframe with retry."""
        angel_interval = _TF_TO_ANGEL[timeframe]

        # Calculate date window (add buffer for holidays/weekends)
        minutes = _tf_minutes(timeframe)
        lookback_days = max(2, (count * minutes) // 375 + 7)
        end_dt   = datetime.now()
        start_dt = end_dt - timedelta(days=lookback_days)

        payload = {
            "exchange":    self._exchange,
            "symboltoken": self._token,
            "interval":    angel_interval,
            "fromdate":    start_dt.strftime("%Y-%m-%d %H:%M"),
            "todate":      end_dt.strftime("%Y-%m-%d %H:%M"),
        }

        for attempt in range(1, self.MAX_RETRIES + 1):
            try:
                await self._rate_limiter.acquire()
                headers = {
                    "Authorization": f"Bearer {self._jwt_token}",
                    "X-PrivateKey":  self._api_key,
                    "Content-Type":  "application/json",
                }
                resp = await self._client.post(_CANDLE, json=payload, headers=headers)

                if resp.status_code == 429:
                    wait = 2 ** attempt
                    logger.warning(f"Rate limited on {timeframe.value} fetch — waiting {wait}s")
                    await asyncio.sleep(wait)
                    continue
                if resp.status_code == 401:
                    logger.warning("Token expired mid-request — re-authenticating")
                    await self.connect()
                    continue

                resp.raise_for_status()
                body = resp.json()

                if not body.get("status"):
                    raise ValueError(f"Angel API error: {body.get('message', 'unknown')}")

                raw = body.get("data") or []
                if not raw:
                    raise ValueError(f"Empty candle data for {timeframe.value}")

                candles = _parse_candles(raw, timeframe, self.symbol)
                # Return only the most recent `count` candles
                return candles[-count:] if len(candles) > count else candles

            except (ValueError, httpx.HTTPError) as exc:
                if attempt < self.MAX_RETRIES:
                    backoff = 2 ** attempt
                    logger.warning(
                        f"Fetch {timeframe.value} attempt {attempt} failed: {exc} — "
                        f"retry in {backoff}s"
                    )
                    await asyncio.sleep(backoff)
                else:
                    raise


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _parse_candles(raw: list, timeframe: Timeframe, symbol: str) -> List[Candle]:
    """
    Convert Angel One raw candle list to core.models.Candle.

    Angel One format: [timestamp_str, open, high, low, close, volume]
    timestamp is ISO-8601 string: "2024-01-15T09:15:00+05:30"
    """
    candles: List[Candle] = []
    for row in raw:
        try:
            ts_raw, o, h, l, c, vol = row[:6]
            # Parse ISO timestamp → Unix milliseconds
            if isinstance(ts_raw, str):
                dt = datetime.fromisoformat(ts_raw.replace("Z", "+00:00"))
            else:
                dt = datetime.fromtimestamp(float(ts_raw) / 1000, tz=timezone.utc)
            ts_ms = int(dt.timestamp() * 1000)

            candles.append(Candle(
                timestamp=ts_ms,
                open=round(float(o), 2),
                high=round(float(h), 2),
                low=round(float(l), 2),
                close=round(float(c), 2),
                volume=round(float(vol), 0),
                timeframe=timeframe,
            ))
        except Exception as exc:
            logger.debug(f"Skipping malformed candle row {row}: {exc}")
    candles.sort(key=lambda x: x.timestamp)
    return candles


def _aggregate_to_h4(h1_candles: List[Candle], target_count: int) -> List[Candle]:
    """
    Aggregate H1 candles into H4 candles (group every 4 consecutive H1 bars).

    Groups are built from the latest candles backward so the most recent H4
    candle is always complete. Candles are labeled Timeframe.H4.
    """
    if not h1_candles:
        return []

    # Group in blocks of 4 from the start (oldest → newest)
    h4: List[Candle] = []
    for i in range(0, len(h1_candles) - 3, 4):
        group = h1_candles[i:i + 4]
        h4.append(Candle(
            timestamp=group[0].timestamp,
            open=group[0].open,
            high=max(c.high for c in group),
            low=min(c.low for c in group),
            close=group[-1].close,
            volume=round(sum(c.volume for c in group), 0),
            timeframe=Timeframe.H4,
        ))

    return h4[-target_count:] if len(h4) > target_count else h4


def _tf_minutes(tf: Timeframe) -> int:
    return {
        Timeframe.M5:  5,
        Timeframe.M15: 15,
        Timeframe.H1:  60,
        Timeframe.H4:  240,
        Timeframe.D1:  375,
    }.get(tf, 5)


# ─────────────────────────────────────────────────────────────────────────────
# CONVENIENCE — load and validate credentials from file
# ─────────────────────────────────────────────────────────────────────────────

def check_credentials(path: str) -> Tuple[bool, str]:
    """
    Return (ready: bool, message: str).
    Called by app.py at startup to decide mock vs live mode.
    """
    creds = load_credentials(path)
    missing = [
        k for k in ("ANGEL_API_KEY", "ANGEL_CLIENT_ID", "ANGEL_MPIN", "ANGEL_TOTP_SECRET")
        if not creds.get(k, "").strip()
    ]
    if missing:
        return False, f"Missing credentials: {missing}"
    return True, "Credentials loaded OK"
