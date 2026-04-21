"""Telegram notification helpers for position updates."""

import logging
import math

import requests

from futures_monitor.config import FuturesMonitorConfig

logger = logging.getLogger(__name__)


def format_price(x: float) -> str:
    """Format a price with magnitude-adaptive precision.

    ≥100 → 2 decimals; ≥1 → 4; ≥0.01 → 6.
    <0.01 → leading-zero count + 2 significant digits
    (e.g. 0.00123456 → 0.0012, 0.00001234 → 0.000012).
    """
    ax = abs(x)
    if ax >= 100:
        return f"{x:.2f}"
    if ax >= 1:
        return f"{x:.4f}"
    if ax >= 0.01:
        return f"{x:.6f}"
    if ax == 0:
        return "0"
    leading_zeros = -math.floor(math.log10(ax)) - 1
    return f"{x:.{leading_zeros + 2}f}"


class NotificationService:
    def __init__(self, config: FuturesMonitorConfig) -> None:
        self.config = config
        self.telegram_bot_token = config.telegram_bot_token.strip()
        self.telegram_chat_id = config.telegram_chat_id.strip()

    def send_message(self, message: str, subject: str = "") -> None:
        if not self.telegram_bot_token or not self.telegram_chat_id:
            logger.warning("Telegram credentials not configured, skip notification")
            return

        url = f"https://api.telegram.org/bot{self.telegram_bot_token}/sendMessage"
        try:
            response = requests.post(
                url,
                json={
                    "chat_id": self.telegram_chat_id,
                    "text": f"{subject}\n\n{message}",
                },
                timeout=10,
            )
            response.raise_for_status()
        except Exception as e:
            logger.exception(f"Error sending Telegram message: {e}")

    def send_position_update(
        self,
        token: str,
        current_price: float,
        stop_loss_price: float,
        entry_price: float,
        side: str,
        stop_win_rate: float,
    ) -> None:
        _fmt = format_price

        if entry_price > 0:
            if side == "long":
                price_change = (current_price - entry_price) / entry_price
            else:
                price_change = (entry_price - current_price) / entry_price
            change_str = f"{price_change * 100:+.2f}%"
        else:
            change_str = "n/a"

        lock_str = f"{stop_win_rate * 100:+.2f}%"

        message = (
            f"[{token}] 移动止损上移\n"
            f"方向: {side}\n"
            f"开仓: {_fmt(entry_price)}\n"
            f"现价: {_fmt(current_price)} ({change_str})\n"
            f"止损: {_fmt(stop_loss_price)} (锁定 {lock_str})"
        )
        self.send_message(message=message, subject=f"[{token}] 止损更新")

    def send_error_alert(self, token: str, error: str) -> None:
        self.send_message(
            message=f"Failed to update stop win price at {token=} error: {error}",
            subject=f"Failed to update stop win price at {token=}",
        )
