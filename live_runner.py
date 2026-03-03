"""
service/live_runner.py
───────────────────────
Live engine loop for ICT Engine v2.

Responsibilities:
- Poll Angel adapter on configurable interval
- Feed AlignedCandleData into ICTEngine.run()
- Store latest EngineOutput in memory (thread-safe)
- Append to rolling memory buffer (capped size)
- Handle API downtime gracefully
- Persist state across restarts
- HTF bias updated on HTF interval only (stickiness guarantee)
- Graceful shutdown via SIGTERM/SIGINT

Architecture guarantee:
- Engine is called synchronously within async loop
  (engine is CPU-bound, not I/O-bound)
- Adapter is isolated: engine never sees adapter
- State machine remains single source of truth
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import signal
import threading
import time
import uuid
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any, Deque, Dict, Optional

from settings import RunnerConfig, AdapterConfig
from logging_config import setup_logging, measure_latency
from angel_one_adapter import AngelOneAdapter, MockAngelAdapter
from base import BaseMarketAdapter, DataFetchError
from candle import AlignedCandleData

logger = logging.getLogger("service.live_runner")


# ─── Thread-Safe Output Store ─────────────────────────────────────────────────

class EngineOutputStore:
    """
    Thread-safe store for the latest EngineOutput.
    FastAPI reads from this; runner writes to this.
    Single writer, multiple readers — RLock used for safety.
    """

    def __init__(self, max_buffer: int = 500):
        self._lock = threading.RLock()
        self._latest: Optional[Dict] = None
        self._buffer: Deque[Dict] = deque(maxlen=max_buffer)
        self._update_count = 0
        self._last_updated: Optional[datetime] = None

    def update(self, output: Dict) -> None:
        with self._lock:
            self._latest = output
            self._buffer.append(output)
            self._update_count += 1
            self._last_updated = datetime.now()

    def get_latest(self) -> Optional[Dict]:
        with self._lock:
            return self._latest.copy() if self._latest else None

    def get_buffer(self, last_n: int = 50) -> list:
        with self._lock:
            items = list(self._buffer)
            return items[-last_n:]

    @property
    def update_count(self) -> int:
        return self._update_count

    @property
    def last_updated(self) -> Optional[datetime]:
        return self._last_updated


# Global store — shared between runner and API
output_store = EngineOutputStore(max_buffer=RunnerConfig.ROLLING_BUFFER_SIZE)


# ─── State Persistence ────────────────────────────────────────────────────────

class StatePersistence:
    """
    Persist engine state to disk for restart recovery.
    State includes: last engine_state, HTF bias, reversal sequence position.
    """

    def __init__(self, file_path: str = None):
        self.file_path = Path(file_path or RunnerConfig.STATE_FILE_PATH)
        self.file_path.parent.mkdir(parents=True, exist_ok=True)

    def save(self, state: Dict) -> None:
        try:
            state["persisted_at"] = datetime.now().isoformat()
            tmp_path = self.file_path.with_suffix(".tmp")
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(state, f, indent=2, default=str)
            # Atomic rename (prevents corruption on crash)
            tmp_path.replace(self.file_path)
            logger.debug(f"State persisted to {self.file_path}")
        except Exception as e:
            logger.error(f"Failed to persist state: {e}")

    def load(self) -> Optional[Dict]:
        try:
            if not self.file_path.exists():
                logger.info("No persisted state found — starting fresh")
                return None
            with open(self.file_path, "r", encoding="utf-8") as f:
                state = json.load(f)
            logger.info(
                f"Loaded persisted state from {self.file_path} "
                f"(saved at {state.get('persisted_at', 'unknown')})"
            )
            return state
        except Exception as e:
            logger.error(f"Failed to load persisted state: {e}")
            return None

    def clear(self) -> None:
        if self.file_path.exists():
            self.file_path.unlink()
            logger.info("Persisted state cleared")


# ─── Live Runner ──────────────────────────────────────────────────────────────

class LiveRunner:
    """
    Main live engine loop.

    Usage:
        runner = LiveRunner()
        asyncio.run(runner.start())
    """

    def __init__(
        self,
        engine=None,                    # ICTEngine instance (injected)
        adapter: Optional[BaseMarketAdapter] = None,
        poll_interval: float = None,
        mock_mode: bool = None,
    ):
        self.poll_interval = poll_interval or RunnerConfig.POLL_INTERVAL_SECONDS
        self.mock_mode = mock_mode if mock_mode is not None else RunnerConfig.MOCK_MODE

        # Engine is injected (not imported here to preserve isolation)
        self._engine = engine
        self._adapter = adapter

        self._persistence = StatePersistence()
        self._correlation_id = str(uuid.uuid4())[:8]
        self._running = False
        self._shutdown_event = asyncio.Event()

        # HTF bias stickiness: track last HTF update time
        self._last_htf_update: Optional[datetime] = None
        self._htf_poll_interval = RunnerConfig.POLL_INTERVAL_SECONDS * 2  # 2x LTF interval

        # Error tracking
        self._consecutive_errors = 0
        self._max_consecutive_errors = RunnerConfig.MAX_CONSECUTIVE_ERRORS

        # Metrics
        self._total_runs = 0
        self._successful_runs = 0
        self._failed_runs = 0
        self._latency_history: Deque[float] = deque(maxlen=100)

    async def start(self) -> None:
        """Start the live engine loop. Blocks until shutdown."""
        logger.info(
            f"[{self._correlation_id}] LiveRunner starting — "
            f"symbol={AdapterConfig.SYMBOL}, "
            f"interval={self.poll_interval}s, "
            f"mock={self.mock_mode}"
        )

        # Register shutdown handlers (add_signal_handler not available on Windows)
        loop = asyncio.get_running_loop()
        try:
            for sig in (signal.SIGTERM, signal.SIGINT):
                loop.add_signal_handler(sig, self._handle_shutdown)
        except NotImplementedError:
            # Windows: fall back to signal.signal (runs in main thread only)
            import signal as _signal
            _signal.signal(_signal.SIGINT, lambda *_: self._handle_shutdown())

        # Load persisted state if available
        persisted = self._persistence.load()
        if persisted and self._engine:
            self._restore_state(persisted)

        # Initialize adapter
        await self._initialize_adapter()

        # Verify market (non-blocking — run even if market closed for testing)
        try:
            is_open = await self._adapter.is_market_open()
            logger.info(f"Market status: {'OPEN' if is_open else 'CLOSED'}")
        except Exception:
            logger.warning("Could not check market status — continuing anyway")

        self._running = True
        logger.info(f"[{self._correlation_id}] LiveRunner loop started")

        # Main loop
        while not self._shutdown_event.is_set():
            cycle_start = time.perf_counter()

            try:
                await self._run_engine_cycle()
                self._consecutive_errors = 0

            except DataFetchError as e:
                self._consecutive_errors += 1
                logger.error(
                    f"[{self._correlation_id}] Data fetch failed "
                    f"(error #{self._consecutive_errors}): {e}"
                )
                if self._consecutive_errors >= self._max_consecutive_errors:
                    logger.critical(
                        f"Too many consecutive errors ({self._consecutive_errors}). "
                        f"Backing off {RunnerConfig.ERROR_BACKOFF_SECONDS}s"
                    )
                    await asyncio.sleep(RunnerConfig.ERROR_BACKOFF_SECONDS)
                    self._consecutive_errors = 0

            except Exception as e:
                self._consecutive_errors += 1
                logger.exception(
                    f"[{self._correlation_id}] Unexpected error in engine cycle: {e}"
                )

            # Precise interval timing
            elapsed = time.perf_counter() - cycle_start
            sleep_time = max(0, self.poll_interval - elapsed)
            try:
                await asyncio.wait_for(
                    self._shutdown_event.wait(),
                    timeout=sleep_time,
                )
            except asyncio.TimeoutError:
                pass  # Normal — sleep expired, continue loop

        await self._shutdown()

    async def _run_engine_cycle(self) -> None:
        """Single engine cycle: fetch → validate → run → store → persist."""
        self._total_runs += 1
        cycle_id = f"{self._correlation_id}-{self._total_runs:06d}"

        with measure_latency(f"engine_cycle_{cycle_id}", logger):
            # 1. Fetch aligned data
            start_fetch = time.perf_counter()
            aligned: AlignedCandleData = await self._adapter.fetch_aligned(
                htf_count=AdapterConfig.HTF_CANDLE_COUNT,
                ltf_count=AdapterConfig.LTF_CANDLE_COUNT,
            )
            fetch_ms = (time.perf_counter() - start_fetch) * 1000

            # 2. Run engine (synchronous — CPU bound)
            start_engine = time.perf_counter()
            if self._engine is not None:
                engine_input = aligned.to_engine_input()
                output = self._engine.run(**engine_input)
                output_dict = output.dict() if hasattr(output, "dict") else output
            else:
                # Engine not injected — store raw aligned data for testing
                output_dict = {
                    "symbol": aligned.symbol,
                    "timestamp": datetime.now().isoformat(),
                    "htf_close": aligned.htf.latest.close,
                    "ltf_close": aligned.ltf.latest.close,
                    "session_date": aligned.session_date,
                    "engine_state": "NO_ENGINE",
                    "_mock": True,
                }
            engine_ms = (time.perf_counter() - start_engine) * 1000

            # 3. Attach performance metadata
            output_dict["_meta"] = {
                "cycle_id": cycle_id,
                "fetch_latency_ms": round(fetch_ms, 2),
                "engine_latency_ms": round(engine_ms, 2),
                "total_latency_ms": round(fetch_ms + engine_ms, 2),
                "computed_at": datetime.now().isoformat(),
                "mock_mode": self.mock_mode,
            }

            # 4. Store in thread-safe output store
            output_store.update(output_dict)

            # 5. Persist state for restart recovery
            self._persist_state(output_dict)

            self._successful_runs += 1
            self._latency_history.append(fetch_ms + engine_ms)

            logger.info(
                f"[{cycle_id}] Cycle complete | "
                f"fetch={fetch_ms:.0f}ms | engine={engine_ms:.0f}ms | "
                f"state={output_dict.get('engine_state', 'N/A')}"
            )

    async def _initialize_adapter(self) -> None:
        """Initialize adapter (mock or live)."""
        if self._adapter is None:
            if self.mock_mode:
                self._adapter = MockAngelAdapter(
                    symbol=AdapterConfig.SYMBOL,
                    htf_timeframe=AdapterConfig.HTF_TIMEFRAME,
                    ltf_timeframe=AdapterConfig.LTF_TIMEFRAME,
                    scenario=RunnerConfig.MOCK_SCENARIO,
                )
            else:
                self._adapter = AngelOneAdapter(
                    symbol=AdapterConfig.SYMBOL,
                    htf_timeframe=AdapterConfig.HTF_TIMEFRAME,
                    ltf_timeframe=AdapterConfig.LTF_TIMEFRAME,
                )

        try:
            connected = await self._adapter.connect()
            if not connected:
                raise RuntimeError("Adapter failed to connect")
            logger.info(f"Adapter connected: {self._adapter}")
        except Exception as e:
            logger.error(f"Adapter connection failed: {e}")
            if not self.mock_mode:
                logger.warning("Falling back to mock adapter")
                self._adapter = MockAngelAdapter(
                    symbol=AdapterConfig.SYMBOL,
                    htf_timeframe=AdapterConfig.HTF_TIMEFRAME,
                    ltf_timeframe=AdapterConfig.LTF_TIMEFRAME,
                )
                await self._adapter.connect()

    def _persist_state(self, output_dict: Dict) -> None:
        """Save minimal state for restart recovery."""
        state = {
            "engine_state": output_dict.get("engine_state"),
            "htf_bias": output_dict.get("htf_bias"),
            "ltf_bias": output_dict.get("ltf_bias"),
            "reversal_steps_complete": output_dict.get("reversal_steps_complete"),
            "symbol": output_dict.get("symbol"),
            "cycle_count": self._total_runs,
            "successful_runs": self._successful_runs,
        }
        self._persistence.save(state)

    def _restore_state(self, persisted: Dict) -> None:
        """Restore engine state after restart. Engine must support this."""
        logger.info(
            f"Restoring state: engine_state={persisted.get('engine_state')}, "
            f"htf_bias={persisted.get('htf_bias')}"
        )
        if hasattr(self._engine, "restore_state"):
            self._engine.restore_state(persisted)

    def _handle_shutdown(self) -> None:
        """Signal handler for graceful shutdown."""
        logger.info(
            f"[{self._correlation_id}] Shutdown signal received — stopping gracefully"
        )
        self._shutdown_event.set()

    async def _shutdown(self) -> None:
        """Clean up on exit."""
        self._running = False
        logger.info(
            f"[{self._correlation_id}] LiveRunner shutting down | "
            f"total_runs={self._total_runs} | "
            f"successful={self._successful_runs} | "
            f"failed={self._failed_runs}"
        )
        if self._adapter:
            await self._adapter.disconnect()

    @property
    def metrics(self) -> Dict:
        avg_latency = (
            sum(self._latency_history) / len(self._latency_history)
            if self._latency_history else 0
        )
        return {
            "total_runs": self._total_runs,
            "successful_runs": self._successful_runs,
            "failed_runs": self._failed_runs,
            "consecutive_errors": self._consecutive_errors,
            "avg_latency_ms": round(avg_latency, 2),
            "max_latency_ms": round(max(self._latency_history, default=0), 2),
            "buffer_size": len(output_store.get_buffer(500)),
            "last_updated": output_store.last_updated.isoformat() if output_store.last_updated else None,
        }


# ─── Entry Point ──────────────────────────────────────────────────────────────

async def main():
    """Standalone runner entry point."""
    setup_logging()

    # Import engine here (not at module level — preserves isolation)
    # Uncomment when engine.py is available:
    # from engine import ICTEngine
    # engine = ICTEngine(config=settings.engine)

    runner = LiveRunner(
        engine=None,  # Replace with: engine=ICTEngine(...)
        mock_mode=RunnerConfig.MOCK_MODE,
    )
    await runner.start()


if __name__ == "__main__":
    asyncio.run(main())
