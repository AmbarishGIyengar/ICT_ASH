"""
runner.py
─────────────────────────────────────────────────────────────────────────────
LiveRunner — Async polling loop that drives the MultiLayerOrchestrator.

Architecture:
  LiveRunner
    ├── EngineOutputStore       — thread-safe rolling buffer (RLock + deque)
    ├── MultiLayerOrchestrator  — 6-phase analysis engine (from engine_stack.py)
    ├── AngelOneLiveAdapter     — live OHLCV from Angel One SmartAPI (live mode)
    └── get_mock_candle_data()  — deterministic synthetic OHLCV (mock mode)

Lifecycle:
  runner = LiveRunner(symbol="NIFTY", scenario="trending_bullish", seed=42)
  await runner.start()       # starts background asyncio task
  store  = runner.store      # thread-safe access to results
  await runner.stop()        # graceful shutdown

Data mode selection:
  live_mode=True  + valid credentials_path → Angel One live data
  live_mode=False OR credentials missing   → mock data (automatic fallback)

Thread safety:
  EngineOutputStore uses an RLock. update() and get_* can be called from
  any thread (e.g. FastAPI response handlers running in a thread pool).
"""
from __future__ import annotations

import asyncio
import collections
import logging
import time
import threading
from typing import Any, Deque, Dict, List, Optional

from core.engine_stack import MultiLayerOrchestrator, StackAIInterpreter
from adapters.mock_adapter import get_mock_candle_data, SCENARIOS
from adapters.angel_one_adapter import AngelOneLiveAdapter, check_credentials

logger = logging.getLogger("ict.runner")


# ─────────────────────────────────────────────────────────────────────────────
# THREAD-SAFE OUTPUT STORE
# ─────────────────────────────────────────────────────────────────────────────

class EngineOutputStore:
    """
    Thread-safe rolling buffer for StackOutput dicts.

    Holds the latest N results produced by LiveRunner.
    Can be read from any thread (FastAPI response handlers).
    """

    def __init__(self, maxlen: int = 200):
        self._lock: threading.RLock = threading.RLock()
        self._buffer: Deque[Dict[str, Any]] = collections.deque(maxlen=maxlen)
        self._latest: Optional[Dict[str, Any]] = None
        self._total_updates: int = 0

    def update(self, stack_dict: Dict[str, Any]) -> None:
        """Append a new StackOutput dict to the buffer (called from async loop)."""
        with self._lock:
            self._buffer.append(stack_dict)
            self._latest = stack_dict
            self._total_updates += 1

    def get_latest(self) -> Optional[Dict[str, Any]]:
        """Return the most recent StackOutput dict, or None if empty."""
        with self._lock:
            return self._latest

    def get_buffer(self, n: int = 50) -> List[Dict[str, Any]]:
        """Return the last N results (oldest-to-newest)."""
        with self._lock:
            buf = list(self._buffer)
        return buf[-n:] if n < len(buf) else buf

    @property
    def total_updates(self) -> int:
        with self._lock:
            return self._total_updates

    @property
    def is_empty(self) -> bool:
        with self._lock:
            return self._latest is None


# ─────────────────────────────────────────────────────────────────────────────
# LIVE RUNNER
# ─────────────────────────────────────────────────────────────────────────────

class LiveRunner:
    """
    Async polling loop. Calls data adapter → engine → store every `interval_s` seconds.

    Data source:
      live_mode=True  + valid credentials_path → Angel One SmartAPI live OHLCV
      live_mode=False OR credentials missing   → deterministic mock data (fallback)

    Designed to be started as a background asyncio task inside a FastAPI lifespan.
    """

    def __init__(
        self,
        symbol: str = "NIFTY",
        scenario: str = "trending_bullish",
        seed: int = 42,
        interval_s: float = 5.0,
        store_maxlen: int = 200,
        include_ai: bool = False,
        ai_api_key: Optional[str] = None,
        live_mode: bool = False,
        credentials_path: Optional[str] = None,
    ):
        if scenario not in SCENARIOS:
            logger.warning(
                f"Unknown scenario '{scenario}' — falling back to 'trending_bullish'"
            )
            scenario = "trending_bullish"

        self.symbol = symbol
        self.scenario = scenario
        self.seed = seed
        self.interval_s = max(interval_s, 1.0)
        self.include_ai = include_ai

        # ── Resolve data mode ──────────────────────────────────────────────────
        self.live_mode = False
        self._angel_adapter: Optional[AngelOneLiveAdapter] = None

        if live_mode and credentials_path:
            ready, msg = check_credentials(credentials_path)
            if ready:
                try:
                    self._angel_adapter = AngelOneLiveAdapter(
                        symbol=symbol,
                        credentials_path=credentials_path,
                    )
                    self.live_mode = True
                    logger.info(f"LiveRunner: live mode enabled | {msg}")
                except Exception as exc:
                    logger.warning(
                        f"LiveRunner: live adapter init failed ({exc}) — "
                        "falling back to mock data"
                    )
            else:
                logger.warning(f"LiveRunner: {msg} — falling back to mock data")
        else:
            if live_mode:
                logger.warning(
                    "LiveRunner: live_mode=True but no credentials_path — "
                    "falling back to mock data"
                )

        self.store: EngineOutputStore = EngineOutputStore(maxlen=store_maxlen)

        ai_interpreter = None
        if include_ai and ai_api_key:
            try:
                ai_interpreter = StackAIInterpreter(api_key=ai_api_key)
            except Exception as exc:
                logger.warning(f"AI interpreter init failed: {exc} — AI disabled")

        self._orchestrator = MultiLayerOrchestrator(
            symbol=symbol,
            ai_interpreter=ai_interpreter,
        )

        self._task: Optional[asyncio.Task] = None
        self._running: bool = False

        # Metrics
        self._cycle_count: int = 0
        self._error_count: int = 0
        self._last_cycle_ms: float = 0.0
        self._last_error: Optional[str] = None
        self._started_at: Optional[float] = None
        self._live_failures: int = 0  # consecutive live fetch failures

        logger.info(
            f"LiveRunner created | symbol={symbol} | "
            f"mode={'LIVE' if self.live_mode else 'MOCK'} | "
            f"scenario={scenario} | interval={self.interval_s}s | "
            f"ai={'on' if include_ai else 'off'}"
        )

    # ── Lifecycle ──────────────────────────────────────────────────────────────

    async def start(self) -> None:
        """Start the background polling loop. Connects live adapter if in live mode."""
        if self._running:
            logger.warning("LiveRunner.start() called but already running")
            return
        if self.live_mode and self._angel_adapter:
            await self._angel_adapter.connect()
        self._running = True
        self._started_at = time.time()
        self._task = asyncio.create_task(self._loop(), name="ict-live-runner")
        logger.info(f"LiveRunner started | mode={'LIVE' if self.live_mode else 'MOCK'}")

    async def stop(self) -> None:
        """Gracefully stop the polling loop and disconnect live adapter."""
        self._running = False
        if self._task and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        if self._angel_adapter:
            await self._angel_adapter.disconnect()
        logger.info(
            f"LiveRunner stopped | cycles={self._cycle_count} | errors={self._error_count}"
        )

    # ── Poll loop ──────────────────────────────────────────────────────────────

    async def _loop(self) -> None:
        """Main polling coroutine. Runs until cancelled."""
        logger.info(
            f"LiveRunner loop starting | mode={'LIVE' if self.live_mode else 'MOCK'} | "
            f"interval={self.interval_s}s"
        )
        while self._running:
            await self._run_cycle()
            await asyncio.sleep(self.interval_s)

    async def _run_cycle(self) -> None:
        """Single analysis cycle: fetch → run engine → store result."""
        t0 = time.perf_counter()
        data_source = "mock"
        try:
            # ── Fetch candle data ──────────────────────────────────────────────
            if self.live_mode and self._angel_adapter:
                try:
                    candle_data = await self._angel_adapter.fetch_all_layers()
                    data_source = "live"
                    self._live_failures = 0
                except Exception as live_exc:
                    self._live_failures += 1
                    logger.warning(
                        f"Live fetch failed (attempt #{self._live_failures}): {live_exc} "
                        "— falling back to mock data for this cycle"
                    )
                    loop = asyncio.get_event_loop()
                    candle_data = await loop.run_in_executor(
                        None,
                        lambda: get_mock_candle_data(scenario=self.scenario, seed=self.seed),
                    )
                    data_source = "mock_fallback"
            else:
                loop = asyncio.get_event_loop()
                candle_data = await loop.run_in_executor(
                    None,
                    lambda: get_mock_candle_data(scenario=self.scenario, seed=self.seed),
                )

            # ── Run multi-layer orchestrator (CPU-bound) ───────────────────────
            loop = asyncio.get_event_loop()
            stack = await loop.run_in_executor(
                None,
                lambda: self._orchestrator.run(candle_data, include_ai=self.include_ai),
            )

            stack_dict = stack.to_dict()
            stack_dict["_runner_cycle"] = self._cycle_count + 1
            stack_dict["_data_source"]  = data_source
            stack_dict["_scenario"]     = self.scenario if data_source != "live" else "live"
            stack_dict["_computed_at_iso"] = time.strftime(
                "%Y-%m-%dT%H:%M:%SZ", time.gmtime(stack.computed_at)
            )

            self.store.update(stack_dict)
            self._cycle_count += 1
            self._last_cycle_ms = (time.perf_counter() - t0) * 1000

            logger.debug(
                f"Cycle {self._cycle_count} complete | "
                f"source={data_source} | "
                f"latency={self._last_cycle_ms:.1f}ms | "
                f"confidence={stack_dict.get('stack_confidence', 0):.1f}"
            )

        except Exception as exc:
            self._error_count += 1
            self._last_error = str(exc)
            logger.error(f"LiveRunner cycle error #{self._error_count}: {exc}", exc_info=True)

    # ── Metrics ───────────────────────────────────────────────────────────────

    @property
    def metrics(self) -> Dict[str, Any]:
        """Snapshot of runner health metrics (safe to call from any thread)."""
        uptime = time.time() - self._started_at if self._started_at else 0.0
        return {
            "running": self._running,
            "data_mode": "live" if self.live_mode else "mock",
            "symbol": self.symbol,
            "scenario": self.scenario if not self.live_mode else "live",
            "cycle_count": self._cycle_count,
            "error_count": self._error_count,
            "live_failures": self._live_failures,
            "last_cycle_ms": round(self._last_cycle_ms, 2),
            "last_error": self._last_error,
            "uptime_s": round(uptime, 1),
            "store_size": self.store.total_updates,
            "interval_s": self.interval_s,
            "ai_enabled": self.include_ai,
        }
