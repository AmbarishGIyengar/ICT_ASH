"""
config/settings.py
──────────────────
Centralized configuration for ICT Engine v2.
All tuneable parameters in one place.
Environment variables override defaults.
Never hardcode in engine or adapter files.
"""

from __future__ import annotations

import os
from typing import Dict, Tuple


def _env_float(key: str, default: float) -> float:
    return float(os.environ.get(key, default))


def _env_int(key: str, default: int) -> int:
    return int(os.environ.get(key, default))


def _env_bool(key: str, default: bool) -> bool:
    val = os.environ.get(key, "").lower()
    if val in ("1", "true", "yes"):
        return True
    if val in ("0", "false", "no"):
        return False
    return default


def _env_str(key: str, default: str) -> str:
    return os.environ.get(key, default)


# ─── Engine Parameters ────────────────────────────────────────────────────────

class EngineConfig:
    # ATR
    ATR_PERIOD: int = _env_int("ICT_ATR_PERIOD", 14)
    ATR_DISPLACEMENT_MULTIPLIER: float = _env_float("ICT_ATR_DISPLACEMENT_MULT", 1.5)

    # Compression detection
    COMPRESSION_ATR_RATIO: float = _env_float("ICT_COMPRESSION_ATR_RATIO", 0.5)
    COMPRESSION_LOOKBACK: int = _env_int("ICT_COMPRESSION_LOOKBACK", 5)
    COMPRESSION_MIN_CANDLES: int = _env_int("ICT_COMPRESSION_MIN_CANDLES", 3)

    # OB validation
    OB_MAX_LOOKBACK: int = _env_int("ICT_OB_MAX_LOOKBACK", 50)
    OB_MIN_QUALITY_SCORE: float = _env_float("ICT_OB_MIN_QUALITY", 0.4)
    OB_MITIGATION_THRESHOLD: float = _env_float("ICT_OB_MITIGATION_PCT", 0.5)

    # Liquidity
    LIQUIDITY_SWING_LOOKBACK: int = _env_int("ICT_LIQ_SWING_LOOKBACK", 20)
    LIQUIDITY_EQUAL_LEVEL_TOLERANCE: float = _env_float("ICT_LIQ_EQL_TOLERANCE", 0.002)

    # HTF Bias stickiness
    HTF_BIAS_MIN_CANDLES: int = _env_int("ICT_HTF_BIAS_MIN_CANDLES", 3)
    HTF_POLL_INTERVAL_SECONDS: int = _env_int("ICT_HTF_POLL_INTERVAL", 3600)  # 1 hour

    # Confidence model weights (must sum to 1.0 conceptually)
    CONFIDENCE_WEIGHTS: Dict[str, float] = {
        "htf_alignment": float(os.environ.get("ICT_CONF_HTF", "0.20")),
        "ob_quality": float(os.environ.get("ICT_CONF_OB", "0.15")),
        "liquidity_tier": float(os.environ.get("ICT_CONF_LIQ", "0.12")),
        "compression": float(os.environ.get("ICT_CONF_COMP", "0.10")),
        "volatility_regime": float(os.environ.get("ICT_CONF_VOL", "0.10")),
        "reversal_sequence": float(os.environ.get("ICT_CONF_REV", "0.12")),
        "displacement": float(os.environ.get("ICT_CONF_DISP", "0.10")),
        "structure_alignment": float(os.environ.get("ICT_CONF_STR", "0.08")),
        "session_context": float(os.environ.get("ICT_CONF_SES", "0.03")),
    }


# ─── Adapter / Broker Config ─────────────────────────────────────────────────

class AdapterConfig:
    # Angel One
    ANGEL_API_KEY: str = _env_str("ANGEL_API_KEY", "")
    ANGEL_CLIENT_ID: str = _env_str("ANGEL_CLIENT_ID", "")
    ANGEL_MPIN: str = _env_str("ANGEL_MPIN", "")
    ANGEL_TOTP_SECRET: str = _env_str("ANGEL_TOTP_SECRET", "")

    # Timeframe mapping per instrument type
    HTF_TIMEFRAME: str = _env_str("ICT_HTF_TIMEFRAME", "ONE_HOUR")
    LTF_TIMEFRAME: str = _env_str("ICT_LTF_TIMEFRAME", "FIVE_MINUTE")
    SYMBOL: str = _env_str("ICT_SYMBOL", "NIFTY")

    # Candle counts
    HTF_CANDLE_COUNT: int = _env_int("ICT_HTF_COUNT", 100)
    LTF_CANDLE_COUNT: int = _env_int("ICT_LTF_COUNT", 200)


# ─── Live Runner Config ───────────────────────────────────────────────────────

class RunnerConfig:
    POLL_INTERVAL_SECONDS: float = _env_float("ICT_POLL_INTERVAL", 30.0)
    ROLLING_BUFFER_SIZE: int = _env_int("ICT_BUFFER_SIZE", 500)
    STATE_FILE_PATH: str = _env_str("ICT_STATE_FILE", "data/engine_state.json")
    MAX_CONSECUTIVE_ERRORS: int = _env_int("ICT_MAX_ERRORS", 5)
    ERROR_BACKOFF_SECONDS: float = _env_float("ICT_ERROR_BACKOFF", 60.0)
    MOCK_MODE: bool = _env_bool("ICT_MOCK_MODE", False)
    MOCK_SCENARIO: str = _env_str("ICT_MOCK_SCENARIO", "trending_bullish")


# ─── API Config ───────────────────────────────────────────────────────────────

class APIConfig:
    HOST: str = _env_str("ICT_API_HOST", "0.0.0.0")
    PORT: int = _env_int("ICT_API_PORT", 8000)
    CORS_ORIGINS: list = os.environ.get("ICT_CORS_ORIGINS", "http://localhost:3000").split(",")
    AI_INTERPRETATION_ENABLED: bool = _env_bool("ICT_AI_ENABLED", False)
    ANTHROPIC_API_KEY: str = _env_str("ANTHROPIC_API_KEY", "")
    SCREENSHOT_MODE_LABEL: str = "NON-DETERMINISTIC — Screenshot Analysis Mode"
    MAX_REQUEST_SIZE_MB: int = _env_int("ICT_MAX_REQUEST_MB", 10)


# ─── Logging Config ───────────────────────────────────────────────────────────

class LogConfig:
    LEVEL: str = _env_str("LOG_LEVEL", "INFO")
    FILE_PATH: str = _env_str("LOG_FILE", "logs/ict_engine.log")
    MAX_BYTES: int = _env_int("LOG_MAX_BYTES", 10_000_000)  # 10 MB
    BACKUP_COUNT: int = _env_int("LOG_BACKUP_COUNT", 5)
    FORMAT: str = "%(asctime)s | %(levelname)-8s | %(name)s | %(correlation_id)s | %(message)s"
    JSON_LOGS: bool = _env_bool("LOG_JSON", False)


# ─── Convenience accessor ─────────────────────────────────────────────────────

class Settings:
    engine = EngineConfig
    adapter = AdapterConfig
    runner = RunnerConfig
    api = APIConfig
    log = LogConfig


settings = Settings()
