"""
daily_optimize.py — 每日 HMM 模型训练

coin_scanner 已完成参数网格搜索和 score_version 标记。
本模块只负责：
1. 读取 active_coins.json
2. 为 strategy_type=hmm_15m 的币种训练 HMM 模型
3. 发 Telegram 通知

独立运行：python -m futures_monitor.daily_optimize
"""

import os
import json
import logging
import time
from datetime import datetime, timezone

import ccxt
import pandas as pd
import requests

logger = logging.getLogger(__name__)

DATA_DAYS = 56

ACTIVE_COINS_PATH = os.path.join(os.path.dirname(__file__), "active_coins.json")


# ── 数据拉取 ──────────────────────────────────────────────────────────────────


def fetch_ohlcv(symbol: str, days: int = DATA_DAYS) -> pd.DataFrame | None:
    """Fetch 1H OHLCV for a futures symbol (e.g. 'BTC/USDT:USDT')."""
    try:
        exchange = ccxt.bitget()
        since_ms = int((time.time() - days * 86400) * 1000)
        all_bars: list[list] = []
        limit = 200
        current_since = since_ms
        while True:
            bars = exchange.fetch_ohlcv(
                symbol, timeframe="1h", since=current_since, limit=limit
            )
            if not bars:
                break
            all_bars.extend(bars)
            if len(bars) < limit:
                break
            current_since = bars[-1][0] + 1
            time.sleep(0.2)

        if not all_bars:
            return None

        df = pd.DataFrame(
            all_bars, columns=["timestamp", "open", "high", "low", "close", "volume"]
        )
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
        df.set_index("timestamp", inplace=True)
        for col in ["open", "high", "low", "close", "volume"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df.dropna(subset=["close"], inplace=True)
        return df
    except Exception as e:
        logger.error(f"Failed to fetch OHLCV for {symbol}: {e}")
        return None


# ── Telegram ──────────────────────────────────────────────────────────────────


def send_telegram(message: str) -> None:
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "")
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "")
    if not token or not chat_id:
        logger.warning(
            "TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID not set, skipping notification"
        )
        return
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    try:
        resp = requests.post(
            url, json={"chat_id": chat_id, "text": message}, timeout=10
        )
        resp.raise_for_status()
        logger.info("Telegram HMM 训练通知已发送")
    except Exception as e:
        logger.error(f"Telegram send failed: {e}")


# ── HMM Training ─────────────────────────────────────────────────────────────


def _train_hmm_models(coins: list[dict]) -> list[str]:
    """Train HMM on 1H data for coins with strategy_type=hmm_15m.
    Returns list of successfully trained token names."""
    hmm_coins = [c for c in coins if c.get("strategy_type") == "hmm_15m"]
    if not hmm_coins:
        logger.info("No hmm_15m coins, skipping HMM training")
        return []

    try:
        from futures_monitor.hmm_regime import MarketRegimeDetector
    except ImportError:
        logger.warning("hmmlearn not installed, skipping HMM training")
        return []

    logger.info(
        f"Training HMM for {len(hmm_coins)} coins: {[c['token'] for c in hmm_coins]}"
    )

    trained: list[str] = []
    for coin in hmm_coins:
        token = coin["token"]
        ccxt_symbol = f"{token}/USDT:USDT"
        try:
            df = fetch_ohlcv(ccxt_symbol, days=DATA_DAYS)
            if df is None or len(df) < 200:
                logger.warning(f"[HMM][{token}] Not enough data for training")
                continue

            # Reset index for HMM (it expects flat DataFrame with close/high/low)
            df_flat = df.reset_index() if isinstance(df.index, pd.DatetimeIndex) else df

            detector = MarketRegimeDetector(token=token)
            result = detector.train(df_flat)
            detector.save()
            logger.info(f"[HMM][{token}] Trained: {result}")
            trained.append(token)
        except Exception as e:
            logger.error(f"[HMM][{token}] Training failed: {e}")

        time.sleep(0.5)

    return trained


# ── 主流程 ────────────────────────────────────────────────────────────────────


def run() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    logger.info("Daily optimize started (HMM training only)")

    # 1. 读 active_coins.json
    try:
        with open(ACTIVE_COINS_PATH) as f:
            active_data = json.load(f)
        coins = active_data.get("coins", [])
    except (FileNotFoundError, json.JSONDecodeError):
        logger.error("active_coins.json not found, run coin_scanner first")
        return

    if not coins:
        logger.error("No active coins")
        return

    # 2. Train HMM for hmm_15m coins
    trained = _train_hmm_models(coins)

    # 3. 更新时间戳
    active_data["updated_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
    with open(ACTIVE_COINS_PATH, "w") as f:
        json.dump(active_data, f, indent=2, ensure_ascii=False)

    # 4. Telegram 通知
    hmm_coins = [c["token"] for c in coins if c.get("strategy_type") == "hmm_15m"]
    lines = [f"📊 每日 HMM 训练完成 ({len(coins)} 币种)"]
    if trained:
        lines.append(f"HMM 已训练: {', '.join(trained)}")
    if set(hmm_coins) - set(trained):
        failed = list(set(hmm_coins) - set(trained))
        lines.append(f"HMM 训练失败: {', '.join(failed)}")
    non_hmm = [c["token"] for c in coins if c.get("strategy_type") != "hmm_15m"]
    if non_hmm:
        lines.append(f"1H 策略 (无需 HMM): {', '.join(non_hmm)}")
    send_telegram("\n".join(lines))
    logger.info(f"Done. HMM trained={trained}")


if __name__ == "__main__":
    run()
