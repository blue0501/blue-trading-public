"""Environment configuration for the futures monitor service."""

import os
from dataclasses import dataclass, field


@dataclass
class FuturesMonitorConfig:
    # Bitget API credentials
    bitget_api_key: str = field(
        default_factory=lambda: os.environ.get("bitget_api_key", "")
    )
    bitget_secret_key: str = field(
        default_factory=lambda: os.environ.get("bitget_secret_key", "")
    )
    bitget_password: str = field(
        default_factory=lambda: os.environ.get("bitget_password", "")
    )

    # Telegram (both required for notifications; empty = disabled)
    telegram_bot_token: str = field(
        default_factory=lambda: os.environ.get("TELEGRAM_BOT_TOKEN", "")
    )
    telegram_chat_id: str = field(
        default_factory=lambda: os.environ.get("TELEGRAM_CHAT_ID", "")
    )

    # Local SQLite state store (trailing stop-loss + closed-position records)
    sqlite_db_path: str = field(
        default_factory=lambda: os.environ.get("SQLITE_DB_PATH", "/app/data/trading.db")
    )

    # Trading parameters
    stop_loss_threshold: float = field(
        default_factory=lambda: float(os.environ.get("STOP_LOSS_THRESHOLD", "0.01"))
    )
    position_poll_interval: int = field(
        default_factory=lambda: int(os.environ.get("POSITION_POLL_INTERVAL", "60"))
    )
    stop_loss_check_interval: int = field(
        default_factory=lambda: int(os.environ.get("STOP_LOSS_CHECK_INTERVAL", "1"))
    )
    log_interval: int = field(
        default_factory=lambda: int(os.environ.get("LOG_INTERVAL", "600"))
    )

    # Margin size threshold for close vs place position
    margin_threshold: float = field(
        default_factory=lambda: float(os.environ.get("MARGIN_THRESHOLD", "40"))
    )

    # ── EMA Strategy parameters ─────────────────────────────────────────
    strategy_enabled: bool = field(
        default_factory=lambda: os.environ.get("STRATEGY_ENABLED", "false").lower()
        == "true"
    )
    strategy_symbol: str = field(
        default_factory=lambda: os.environ.get("STRATEGY_SYMBOL", "BTCUSDT")
    )
    ema_s: int = field(default_factory=lambda: int(os.environ.get("EMA_S", "13")))
    ema_m: int = field(default_factory=lambda: int(os.environ.get("EMA_M", "34")))
    ema_l: int = field(default_factory=lambda: int(os.environ.get("EMA_L", "55")))
    atr_sl_mult: float = field(
        default_factory=lambda: float(os.environ.get("ATR_SL_MULT", "2.0"))
    )
    atr_tp_mult: float = field(
        default_factory=lambda: float(os.environ.get("ATR_TP_MULT", "3.5"))
    )
    adx_trend: float = field(
        default_factory=lambda: float(os.environ.get("ADX_TREND", "25.0"))
    )
    adx_range: float = field(
        default_factory=lambda: float(os.environ.get("ADX_RANGE", "20.0"))
    )
    strategy_position_pct: float = field(
        default_factory=lambda: float(os.environ.get("STRATEGY_POSITION_PCT", "0.3"))
    )
    strategy_leverage: int = field(
        default_factory=lambda: int(os.environ.get("STRATEGY_LEVERAGE", "5"))
    )
    # Minimum available balance (USDT) to auto-trade; below this only sends signal
    strategy_min_balance: float = field(
        default_factory=lambda: float(os.environ.get("STRATEGY_MIN_BALANCE", "30"))
    )
