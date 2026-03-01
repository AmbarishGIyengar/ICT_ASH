"""
config/logging_config.py
─────────────────────────
Structured logging with:
- Rotating log files
- Correlation ID injection
- JSON output option
- Performance timing support
- Error classification
"""

from __future__ import annotations

import json
import logging
import logging.handlers
import os
import time
from contextlib import contextmanager
from typing import Optional

from config.settings import LogConfig


class CorrelationFilter(logging.Filter):
    """Injects correlation_id into all log records."""

    def filter(self, record: logging.LogRecord) -> bool:
        if not hasattr(record, "correlation_id"):
            record.correlation_id = "--------"
        return True


class JSONFormatter(logging.Formatter):
    """Structured JSON log formatter for production."""

    def format(self, record: logging.LogRecord) -> str:
        log_data = {
            "timestamp": self.formatTime(record, self.datefmt),
            "level": record.levelname,
            "logger": record.name,
            "correlation_id": getattr(record, "correlation_id", "--------"),
            "message": record.getMessage(),
            "module": record.module,
            "function": record.funcName,
            "line": record.lineno,
        }

        if record.exc_info:
            log_data["exception"] = self.formatException(record.exc_info)

        # Attach any extra fields
        for key, val in record.__dict__.items():
            if key not in (
                "args", "asctime", "created", "exc_info", "exc_text",
                "filename", "funcName", "id", "levelname", "levelno",
                "lineno", "module", "msecs", "message", "msg", "name",
                "pathname", "process", "processName", "relativeCreated",
                "stack_info", "thread", "threadName", "correlation_id",
            ) and not key.startswith("_"):
                log_data[key] = val

        return json.dumps(log_data)


class ErrorClassifier:
    """Classify errors by type for monitoring."""

    CLASSIFICATIONS = {
        "AuthenticationError": "auth_failure",
        "RateLimitError": "rate_limit",
        "DataFetchError": "data_fetch",
        "StaleDataError": "stale_data",
        "ConnectionError": "network",
        "TimeoutError": "timeout",
        "ValidationError": "validation",
        "IllegalTransitionError": "state_machine",
        "KeyError": "programming",
        "ValueError": "validation",
        "RuntimeError": "runtime",
    }

    @classmethod
    def classify(cls, exc: Exception) -> str:
        exc_type = type(exc).__name__
        return cls.CLASSIFICATIONS.get(exc_type, "unknown")


def setup_logging(
    level: str = None,
    file_path: str = None,
    json_logs: bool = None,
    max_bytes: int = None,
    backup_count: int = None,
) -> None:
    """
    Initialize application-wide logging.
    Call once at startup.
    """
    level = level or LogConfig.LEVEL
    file_path = file_path or LogConfig.FILE_PATH
    json_logs = json_logs if json_logs is not None else LogConfig.JSON_LOGS
    max_bytes = max_bytes or LogConfig.MAX_BYTES
    backup_count = backup_count or LogConfig.BACKUP_COUNT

    # Ensure log directory exists
    os.makedirs(os.path.dirname(file_path), exist_ok=True)

    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, level.upper(), logging.INFO))

    # Remove existing handlers
    root_logger.handlers.clear()

    # Select formatter
    if json_logs:
        formatter = JSONFormatter()
    else:
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(name)-30s | %(correlation_id)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

    # Correlation filter
    corr_filter = CorrelationFilter()

    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    console_handler.addFilter(corr_filter)
    root_logger.addHandler(console_handler)

    # Rotating file handler
    file_handler = logging.handlers.RotatingFileHandler(
        filename=file_path,
        maxBytes=max_bytes,
        backupCount=backup_count,
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)
    file_handler.addFilter(corr_filter)
    root_logger.addHandler(file_handler)

    # Separate error log
    error_path = file_path.replace(".log", "_errors.log")
    error_handler = logging.handlers.RotatingFileHandler(
        filename=error_path,
        maxBytes=max_bytes,
        backupCount=backup_count,
        encoding="utf-8",
    )
    error_handler.setLevel(logging.ERROR)
    error_handler.setFormatter(formatter)
    error_handler.addFilter(corr_filter)
    root_logger.addHandler(error_handler)

    logging.getLogger("aiohttp").setLevel(logging.WARNING)
    logging.getLogger("asyncio").setLevel(logging.WARNING)

    root_logger.info(
        f"Logging initialized: level={level}, file={file_path}, json={json_logs}"
    )


@contextmanager
def measure_latency(operation: str, logger: logging.Logger = None):
    """Context manager to measure and log operation latency."""
    start = time.perf_counter()
    log = logger or logging.getLogger("performance")
    try:
        yield
    finally:
        elapsed_ms = (time.perf_counter() - start) * 1000
        log.info(
            f"LATENCY | {operation} | {elapsed_ms:.2f}ms",
            extra={"operation": operation, "latency_ms": elapsed_ms},
        )


def get_logger(name: str, correlation_id: Optional[str] = None) -> logging.Logger:
    """Get a named logger with optional correlation ID binding."""
    logger = logging.getLogger(name)
    if correlation_id:
        logger = logging.LoggerAdapter(
            logger, extra={"correlation_id": correlation_id}
        )
    return logger
