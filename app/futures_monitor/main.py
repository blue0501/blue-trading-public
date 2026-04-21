"""
Futures Monitor — standalone entry point.

Usage:
    python -m futures_monitor.main

This service:
  1. Immediately starts WebSocket + PositionMonitor (no blocking on scan).
  2. Runs coin_scanner in background thread on startup.
  3. Every 24h: re-runs scanner + optimizer, dynamically updates WS subscriptions.
  4. Runs indefinitely — designed to be deployed as a Docker container on EC2.
"""

import json
import logging
import os
import time
import threading
from datetime import datetime, timezone, timedelta

from dotenv import load_dotenv

# Load .env before any other imports that might read env vars
load_dotenv()

from bitget_connector.connector import BitgetConnector
from bitget_connector.websocket import BitgetWebsocketConnector
from futures_monitor.config import FuturesMonitorConfig
from futures_monitor.monitor import PositionMonitor
import futures_monitor

LOG_LEVEL = os.environ.get("LOG_LEVEL", "DEBUG").upper()
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.DEBUG),
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    force=True,
)
logger = logging.getLogger(__name__)

DAILY_RESCAN_HOUR_UTC = 0  # 00:00 UTC = 08:00 Beijing

BITGET_REFERRAL_URL = (
    "https://www.abcdstable.com/zh-CN/referral/register"
    "?clacCode=3SEGY99S"
    "&from=%2Fzh-CN%2Fevents%2Freferral-all-program"
    "&source=events&utmSource=PremierInviter"
)


def _has_bitget_keys(config: FuturesMonitorConfig) -> bool:
    return bool(
        config.bitget_api_key.strip()
        and config.bitget_secret_key.strip()
        and config.bitget_password.strip()
    )


def _print_no_account_banner() -> None:
    """Print friendly signal-only-mode banner when Bitget credentials are missing."""
    banner = (
        "\n"
        "============================================================\n"
        "  No Bitget API credentials detected — running in SIGNAL-ONLY mode\n"
        "============================================================\n"
        "Position monitoring and order execution are disabled.\n"
        "Strategy signals will still be computed from public market data\n"
        "and sent to Telegram (if configured).\n"
        "\n"
        "Want the full bot (auto-trading + trailing stop-loss)?\n"
        "Sign up for Bitget via this referral link (costs you nothing,\n"
        "helps support this open-source project):\n"
        "\n"
        f"  {BITGET_REFERRAL_URL}\n"
        "\n"
        "Then create an API key (read + trade permission) and set these\n"
        "environment variables in docker/futures-monitor/.env:\n"
        "  bitget_api_key=...\n"
        "  bitget_secret_key=...\n"
        "  bitget_password=...\n"
        "============================================================\n"
    )
    print(banner, flush=True)


def _register_signal_only_callbacks(
    ws: BitgetWebsocketConnector, config: FuturesMonitorConfig
) -> None:
    """Register WS candle-close callbacks that compute signals + notify Telegram.
    No orders placed, no account access."""
    from futures_monitor.strategy import EMAStrategy
    from futures_monitor.notifications import NotificationService, format_price

    strategy = EMAStrategy(config)
    notification = NotificationService(config)

    def _fmt(signal, timeframe: str) -> str:
        direction = "做多" if signal.side == "long" else "做空"
        return (
            f"📊 策略信号 [{signal.token} {timeframe}] (signal-only)\n"
            f"{direction} | 模式: {signal.mode}\n"
            f"入场价: {format_price(signal.entry_price)}\n"
            f"止损: {format_price(signal.sl_price)}\n"
            f"止盈: {format_price(signal.tp_price)}\n"
            f"ADX: {signal.adx:.1f} | ATR: {format_price(signal.atr)}\n"
            f"原因: {signal.reason}"
        )

    def _on_1h(token: str, candles: list[dict]) -> None:
        try:
            sig = strategy.on_candle_closed(token, candles)
            if sig:
                logger.info(f"[{token}] 1H signal: {sig.side} @ {sig.entry_price}")
                notification.send_message(_fmt(sig, "1H"), subject=f"信号 {token}")
        except Exception as e:
            logger.error(f"[{token}] 1H signal error: {e}", exc_info=True)

    def _on_15m(token: str, candles: list[dict]) -> None:
        try:
            if strategy.get_strategy_type(token) not in ("hmm_15m", "15m_adaptive"):
                return
            sig = strategy.on_candle_closed_15m(token, candles)
            if sig:
                logger.info(f"[{token}] 15m signal: {sig.side} @ {sig.entry_price}")
                notification.send_message(_fmt(sig, "15m"), subject=f"信号 {token}")
        except Exception as e:
            logger.error(f"[{token}] 15m signal error: {e}", exc_info=True)

    ws.set_on_candle_closed(_on_1h)
    ws.set_on_candle_closed_15m(_on_15m)
    logger.info("Signal-only callbacks registered (no orders will be placed).")


def _read_active_coins() -> list[dict]:
    """Read active_coins.json and return list of coin dicts."""
    active_coins_path = os.path.join(
        os.path.dirname(futures_monitor.__file__), "active_coins.json"
    )
    try:
        with open(active_coins_path) as f:
            active = json.load(f)
        return active.get("coins", [])
    except (FileNotFoundError, json.JSONDecodeError):
        return []


def _read_active_coin_symbols() -> list[str]:
    """Read active_coins.json and return list of symbol strings (e.g. 'SOLUSDT')."""
    return [c["symbol"] for c in _read_active_coins()]


def _setup_margin_and_leverage(
    connector: BitgetConnector, symbol: str, config: FuturesMonitorConfig
) -> None:
    """Set isolated margin mode and leverage for a symbol (best-effort, log on failure)."""
    try:
        connector.set_margin_mode(symbol=symbol, margin_mode="isolated")
    except Exception as e:
        logger.warning(f"[{symbol}] set_margin_mode failed (may already be set): {e}")
    try:
        connector.set_leverage(
            symbol=symbol, leverage=config.strategy_leverage, margin_mode="isolated"
        )
    except Exception as e:
        logger.warning(f"[{symbol}] set_leverage failed (may already be set): {e}")


def _run_scan_and_update_ws(
    ws: BitgetWebsocketConnector, include_optimize: bool = False
) -> None:
    """Run coin_scanner (and optionally daily_optimize), then update WS candle subscriptions."""
    logger.info("=== Running coin_scanner ===")
    try:
        from futures_monitor.coin_scanner import run_scan

        run_scan()
        logger.info("coin_scanner completed")
    except Exception as e:
        logger.error(f"coin_scanner failed: {e}", exc_info=True)

    if include_optimize:
        logger.info("=== Running daily_optimize ===")
        try:
            from futures_monitor.daily_optimize import run as run_optimize

            run_optimize()
            logger.info("daily_optimize completed")
        except Exception as e:
            logger.error(f"daily_optimize failed: {e}", exc_info=True)

    # Update WS candle subscriptions (1H for all, 15m for hmm_15m/15m_adaptive coins)
    coins = _read_active_coins()
    new_tokens = set()
    tokens_15m = set()
    for c in coins:
        token = c.get("token", c.get("symbol", "").replace("USDT", ""))
        new_tokens.add(token)
        if c.get("strategy_type") in ("hmm_15m", "15m_adaptive"):
            tokens_15m.add(token)

    current_tokens = set(ws.historical_candles.keys())
    current_15m_tokens = set(ws.historical_candles_15m.keys())

    config = FuturesMonitorConfig()
    connector = (
        BitgetConnector(
            api_key=config.bitget_api_key,
            api_secret=config.bitget_secret_key,
            passphrase=config.bitget_password,
        )
        if _has_bitget_keys(config)
        else None
    )

    # Subscribe new 1H tokens
    for token in new_tokens - current_tokens:
        symbol = f"{token}USDT"
        if connector is not None:
            _setup_margin_and_leverage(connector, symbol, config)
        ws.candles_subscriber(token, timeframe="1h", subscription="subscribe")
        logger.info(f"[scan] Subscribed 1H candles for {token}")

    # Unsubscribe removed 1H tokens
    for token in current_tokens - new_tokens:
        ws.candles_subscriber(token, timeframe="1h", subscription="unsubscribe")
        logger.info(f"[scan] Unsubscribed 1H candles for {token}")

    # Subscribe 15m for coins needing 15m candles
    for token in tokens_15m - current_15m_tokens:
        ws.candles_subscriber(token, timeframe="15m", subscription="subscribe")
        logger.info(f"[scan] Subscribed 15m candles for {token}")

    # Unsubscribe 15m for coins no longer needing 15m
    for token in current_15m_tokens - tokens_15m:
        ws.candles_subscriber(token, timeframe="15m", subscription="unsubscribe")
        logger.info(f"[scan] Unsubscribed 15m candles for {token}")

    logger.info(
        f"[scan] Active tokens: {sorted(new_tokens)}, "
        f"15m tokens: {sorted(tokens_15m)}"
    )


def _seconds_until_next(hour_utc: int) -> float:
    """Calculate seconds until the next occurrence of hour_utc:00 UTC."""
    now = datetime.now(timezone.utc)
    target = now.replace(hour=hour_utc, minute=0, second=0, microsecond=0)
    if target <= now:
        target += timedelta(days=1)
    return (target - now).total_seconds()


def daily_rescan_loop(ws: BitgetWebsocketConnector) -> None:
    """Background thread: re-run scanner + optimizer daily at fixed UTC hour."""
    while True:
        wait = _seconds_until_next(DAILY_RESCAN_HOUR_UTC)
        logger.info(
            f"Next daily rescan at {DAILY_RESCAN_HOUR_UTC:02d}:00 UTC "
            f"(in {wait / 3600:.1f}h)"
        )
        time.sleep(wait)
        _run_scan_and_update_ws(ws, include_optimize=True)


def main() -> None:
    config = FuturesMonitorConfig()
    has_keys = _has_bitget_keys(config)

    if not has_keys:
        _print_no_account_banner()

    # Step 1: Connect WebSocket. Public stream always; private only with keys.
    logger.info("Initializing WebSocket connector (futures mode)...")
    ws = BitgetWebsocketConnector(
        api_key=config.bitget_api_key,
        api_secret_key=config.bitget_secret_key,
        api_pass_phrase=config.bitget_password,
        is_need_login=has_keys,
        is_public=True,
        is_spot=False,
    )
    ws.connect_to_websocket(is_public=True)
    if has_keys:
        ws.connect_private()
    logger.info("WebSocket connected.")

    # Step 2: With keys → PositionMonitor (polling + trailing SL + auto-order).
    #         Without keys → register signal-only callbacks (Telegram notify only).
    if has_keys:
        logger.info("Starting PositionMonitor...")
        monitor = PositionMonitor(config=config, websocket=ws)
        monitor.start()
        logger.info("PositionMonitor running.")
    else:
        _register_signal_only_callbacks(ws, config)

    # Step 3: Run startup scan in background (skip with SKIP_STARTUP_SCAN=true)
    skip_scan = os.environ.get("SKIP_STARTUP_SCAN", "false").lower() == "true"
    connector = (
        BitgetConnector(
            api_key=config.bitget_api_key,
            api_secret=config.bitget_secret_key,
            passphrase=config.bitget_password,
        )
        if has_keys
        else None
    )
    if skip_scan:
        # Use existing active_coins.json if available
        symbols = _read_active_coin_symbols()
        for sym in symbols:
            token = sym.replace("USDT", "") if sym.endswith("USDT") else sym
            if connector is not None:
                _setup_margin_and_leverage(connector, sym, config)
            ws.candles_subscriber(token, timeframe="1h", subscription="subscribe")
        logger.info(
            f"Startup scan skipped (SKIP_STARTUP_SCAN=true), using existing {len(symbols)} coins"
        )
    else:
        threading.Thread(
            target=_run_scan_and_update_ws,
            args=(ws,),
            kwargs={"include_optimize": False},
            daemon=True,
            name="startup-scan",
        ).start()
        logger.info("Startup scan launched in background.")

    # Step 4: Start daily rescan loop in background
    threading.Thread(
        target=daily_rescan_loop,
        args=(ws,),
        daemon=True,
        name="daily-rescan",
    ).start()
    logger.info(
        f"Daily rescan loop started (at {DAILY_RESCAN_HOUR_UTC:02d}:00 UTC daily)."
    )

    logger.info("Futures Monitor is running. Press Ctrl+C to stop.")
    try:
        while True:
            time.sleep(60)
    except KeyboardInterrupt:
        logger.info("Shutting down...")


if __name__ == "__main__":
    main()
