import logging
from typing import Any, Literal

import ccxt

from bitget_connector.models import PositionInfo

logger = logging.getLogger(__name__)


class BitgetFuturesApi:
    """Minimal futures API wrapper used by futures_monitor.

    This adapter only relies on ccxt and avoids the legacy local app/bitget package.
    """

    def __init__(self, api_key: str, secret_key: str, passphrase: str) -> None:
        self.exchange = ccxt.bitget(
            {
                "apiKey": api_key,
                "secret": secret_key,
                "password": passphrase,
            }
        )

    def get_all_futures_positions(self) -> list[PositionInfo]:
        positions = self.exchange.private_mix_get_v2_mix_position_all_position(
            params={
                "marginCoin": "USDT",
                "productType": "USDT-FUTURES",
            }
        )
        return [PositionInfo(**position) for position in positions.get("data", [])]

    def place_market_order(
        self,
        token: str,
        side: Literal["buy", "sell"],
        trade_side: Literal["open", "close"],
        size: float,
        margin_mode: str = "crossed",
    ) -> Any:
        if size <= 0:
            raise ValueError("Order size must be greater than 0")

        self.exchange.private_mix_post_v2_mix_order_place_order(
            params={
                "symbol": token,
                "productType": "USDT-FUTURES",
                "marginMode": margin_mode.lower(),
                "marginCoin": "USDT",
                "size": self.format_size(token=token, size=size),
                "side": side,
                "tradeSide": trade_side,
                "orderType": "market",
            }
        )

    def place_limit_order(
        self,
        token: str,
        side: Literal["buy", "sell"],
        trade_side: Literal["open", "close"],
        size: float,
        price: float,
        margin_mode: str = "crossed",
    ) -> Any:
        """Place a limit (maker) order. Lower fees than market orders."""
        if size <= 0:
            raise ValueError("Order size must be greater than 0")

        self.exchange.private_mix_post_v2_mix_order_place_order(
            params={
                "symbol": token,
                "productType": "USDT-FUTURES",
                "marginMode": margin_mode.lower(),
                "marginCoin": "USDT",
                "size": self.format_size(token=token, size=size),
                "price": self.optimize_number(price),
                "side": side,
                "tradeSide": trade_side,
                "orderType": "limit",
                "force": "gtc",
            }
        )

    def close_position(self, token: str, hold_side: str) -> Any:
        self.exchange.private_mix_post_v2_mix_order_close_positions(
            params={
                "symbol": token,
                "holdSide": hold_side,
                "productType": "USDT-FUTURES",
            }
        )

    def set_position_stop_loss_for_futures(
        self,
        token: str,
        preset_stop_loss: float,
        hold_side: str,
        client_oid: str = None,
    ) -> None:
        if token.endswith("USDT"):
            token = token.replace("USDT", "")

        self.exchange.private_mix_post_mix_v1_plan_placepositionstpsl(
            params={
                "marginCoin": "USDT",
                "symbol": f"{token}USDT_UMCBL",
                "triggerPrice": self.optimize_number(preset_stop_loss),
                "planType": "loss_plan",
                "holdSide": hold_side,
                "triggerType": "mark_price",
                "clientOid": client_oid,
            }
        )

    def set_position_stop_loss_for_futures_v2(
        self, token: str, preset_stop_loss: float, hold_side: str
    ) -> None:
        self.exchange.private_mix_post_v2_mix_order_place_tpsl_order(
            params={
                "symbol": token,
                "productType": "USDT-FUTURES",
                "marginCoin": "USDT",
                "holdSide": hold_side,
                "triggerPrice": self.optimize_number(preset_stop_loss),
                "planType": "pos_loss",
            }
        )

    def format_size(self, token: str, size: float) -> str:
        try:
            if not getattr(self.exchange, "markets", None):
                self.exchange.load_markets()
            return self.exchange.amount_to_precision(self._to_ccxt_symbol(token), size)
        except Exception:
            return f"{size:.8f}".rstrip("0").rstrip(".")

    def _to_ccxt_symbol(self, token: str) -> str:
        base = token[:-4] if token.endswith("USDT") else token
        return f"{base}/USDT:USDT"

    def optimize_number(self, num: float) -> str:
        if num >= 10:
            if num >= 10000:
                return f"{int(num)}"
            if num >= 100:
                return f"{num:.1f}"
            return f"{num:.2f}"

        if num < 0.01:
            str_num = f"{num:.10f}".lstrip("0")
            first_non_zero = str_num.find(".") + 1
            while first_non_zero < len(str_num) and str_num[first_non_zero] == "0":
                first_non_zero += 1
            return str_num[: first_non_zero + 4]

        if num > 0.5:
            return f"{num:.3f}"
        if num > 0.1 or num > 0.05:
            return f"{num:.4f}"
        if num > 0.01:
            return f"{num:.5f}"

        str_num = f"{num:.10f}".lstrip("0")
        first_non_zero = str_num.find(".") + 1
        while first_non_zero < len(str_num) and str_num[first_non_zero] == "0":
            first_non_zero += 1
        return str_num[: first_non_zero + 3]
