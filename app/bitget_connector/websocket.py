# Bitget WebSocket Connector
# https://www.bitget.com/api-doc/common/intro
# Refactored to use bitget 0.0.127 (CCXT-based BitgetWs)
# Note: If the local app/bitget/ package shadows the PyPI bitget package,
#       rename the local package to avoid import conflicts.
import asyncio
import logging
import sys
import time

# aiodns requires SelectorEventLoop on Windows
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
from concurrent.futures import Future
from threading import Thread
from datetime import datetime
from queue import Queue
from typing import Any, Callable, Literal
from bitget import BitgetWs

from bitget_connector.models import (
    WebSocketTickerModel,
    CandleDataModel,
    SpotOrderDataModel,
    WebSocketFuturesTickerModel,
)

logger = logging.getLogger(__name__)


class BitgetWebsocketConnector:
    def __init__(
        self,
        api_key: str = None,
        api_secret_key: str = None,
        api_pass_phrase: str = None,
        is_need_login: bool = False,
        is_public: bool = True,
        is_spot: bool = True,
        candle_5m_tokens: list[str] = [],
        candle_1m_tokens: list[str] = [],
        candle_1h_tokens: list[str] = [],
        tokens: list[str] = [],
    ) -> None:
        self.historical_candles: dict[str, list[dict[str, int | float]]] = {}
        self.tokens: list[str] = tokens
        self.spot_tokens: list[str] = []
        self.api_key = api_key
        self.api_secret_key = api_secret_key
        self.passphrase = api_pass_phrase
        self.is_need_login = is_need_login
        self.is_public = is_public
        self.is_spot = is_spot
        self.candle_5m_tokens = candle_5m_tokens
        self.candle_1m_tokens = candle_1m_tokens
        self.candle_1h_tokens = candle_1h_tokens
        self.subscribed_tokens: list[str] = []
        self.spot_orders: dict[str, list[SpotOrderDataModel]] = {}
        self.token_last_prices: dict[
            str, WebSocketTickerModel | WebSocketFuturesTickerModel | None
        ] = {}
        self._ws: BitgetWs | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: Thread | None = None
        self._watch_futures: dict[str, Future] = {}
        # 私有 WS（认证，仓位推送）
        self._ws_private: BitgetWs | None = None
        self._loop_private: asyncio.AbstractEventLoop | None = None
        self._thread_private: Thread | None = None
        self._watch_futures_private: dict[str, Future] = {}
        # key="{instType}:{instId}:{holdSide}", value=原始 position dict
        self.live_positions: dict[str, dict] = {}
        # Callback when a 1H candle closes: fn(token: str, candles: list[dict])
        self._on_candle_closed: Callable[[str, list[dict]], None] | None = None
        # Callback when a 15m candle closes: fn(token: str, candles: list[dict])
        self._on_candle_closed_15m: Callable[[str, list[dict]], None] | None = None
        # 15m candle storage (separate from 1H historical_candles)
        self.historical_candles_15m: dict[str, list[dict]] = {}
        # Queue for ticker price updates → consumed by stop-loss loop
        self.ticker_queue: Queue[tuple[str, float]] = Queue()

    def _create_ws_client(self) -> BitgetWs:
        config: dict[str, Any] = {}
        if self.is_need_login and self.api_key:
            config["apiKey"] = self.api_key
            config["secret"] = self.api_secret_key
            config["password"] = self.passphrase
        if not self.is_spot:
            config["options"] = {"defaultType": "swap"}
        return BitgetWs(config)

    def _to_ccxt_symbol(self, token: str) -> str:
        if token.endswith("USDT"):
            token = token.replace("USDT", "")
        return f"{token}/USDT" if self.is_spot else f"{token}/USDT:USDT"

    # ── Async watch loops ──────────────────────────────────────────────

    async def _watch_ticker(self, symbol: str):
        token_base = symbol.split("/")[0]
        first_tick = True
        while True:
            try:
                ticker = await self._ws.watch_ticker(symbol)
                info = ticker.get("info", {})
                if first_tick:
                    logger.info(
                        f"[ticker] First tick received for {symbol}, keys={list(info.keys())[:5]}"
                    )
                    first_tick = False
                if self.is_spot:
                    model = WebSocketTickerModel(**info)
                    self.token_last_prices[token_base] = model
                else:
                    model = WebSocketFuturesTickerModel(**info)
                    self.token_last_prices[model.instId] = model
                    self.ticker_queue.put_nowait((model.instId, float(model.lastPr)))
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Error watching ticker for {symbol}: {e}", exc_info=True)
                await asyncio.sleep(1)

    async def _watch_ohlcv(self, symbol: str, timeframe: str):
        token = symbol.split("/")[0]
        # Use separate storage for 15m vs 1H
        if timeframe == "15m":
            storage_dict = self.historical_candles_15m
        else:
            storage_dict = self.historical_candles
        if token not in storage_dict:
            storage_dict[token] = []
        # last_was_merge: True = we were receiving live ticks for the forming candle.
        #   append after merge = genuine close → fire callback.
        #   append after append = snapshot/reconnect replay → skip.
        # Works for both startup and daily reconnect, no separate "snapshot" phase.
        last_was_merge = False
        last_processed_ts: int = 0
        while True:
            try:
                ohlcvs = await self._ws.watch_ohlcv(symbol, timeframe)
                for ohlcv in ohlcvs:
                    candle = CandleDataModel(
                        timestamp=ohlcv[0],
                        open=ohlcv[1],
                        high=ohlcv[2],
                        low=ohlcv[3],
                        close=ohlcv[4],
                        volume=ohlcv[5],
                        quote_volume=0,
                        usdt_volume=0,
                    )
                    history = storage_dict[token]
                    if history and candle.timestamp == history[-1].get("timestamp"):
                        # Same candle — merge in place (forming candle tick)
                        history[-1] = candle.model_dump()
                        if not last_was_merge:
                            last_was_merge = True
                            # Seed last_processed_ts so we skip existing history
                            if len(history) >= 2:
                                last_processed_ts = history[-2].get("timestamp", 0)
                            logger.info(
                                f"[{token}] {timeframe} live: {len(history)} candles"
                            )
                    else:
                        # New timestamp — append
                        storage_dict[token].append(candle.model_dump())
                        # Only fire if previous was merge (= we were live, not replaying)
                        history = storage_dict[token]
                        # Pick the right callback for this timeframe
                        callback = None
                        if timeframe == "1h" and self._on_candle_closed:
                            callback = self._on_candle_closed
                        elif timeframe == "15m" and self._on_candle_closed_15m:
                            callback = self._on_candle_closed_15m

                        if last_was_merge and len(history) >= 3 and callback:
                            closed_ts = history[-2].get("timestamp", 0)
                            if closed_ts > last_processed_ts:
                                closed_dt = datetime.fromtimestamp(
                                    closed_ts / 1000
                                ).isoformat(" ", timespec="seconds")
                                logger.info(
                                    f"[{token}] {timeframe} candle closed: {closed_dt}, "
                                    f"candles={len(history)}"
                                )
                                last_processed_ts = closed_ts
                                try:
                                    snap = list(history)
                                    callback(token, snap)
                                except Exception as cb_err:
                                    logger.error(
                                        f"on_candle_closed callback error for {token}/{timeframe}: {cb_err}"
                                    )
                    history = storage_dict[token]
                    max_candles = 700 if timeframe == "1h" else 2000
                    trim_to = 500 if timeframe == "1h" else 1500
                    if len(history) > max_candles:
                        storage_dict[token] = history[-trim_to:]
                        last_dt = datetime.fromtimestamp(
                            int(candle.timestamp) / 1000
                        ).isoformat(" ", timespec="seconds")
                        logger.info(
                            f"History > {max_candles}, trimming at {token}, last record: {last_dt}"
                        )
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Error watching OHLCV for {symbol}: {e}")
                await asyncio.sleep(1)

    async def _watch_orders(self, symbol: str):
        token = symbol.split("/")[0]
        if token not in self.spot_orders:
            self.spot_orders[token] = []
        while True:
            try:
                orders = await self._ws.watch_orders(symbol)
                for order in orders:
                    info = order.get("info", {})
                    spot_order = SpotOrderDataModel(**info)
                    self.spot_orders[token].append(spot_order)
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Error watching orders for {symbol}: {e}")
                await asyncio.sleep(1)

    # ── Event loop management ──────────────────────────────────────────

    async def _keep_alive(self):
        while True:
            await asyncio.sleep(1)

    def _run_event_loop(self):
        asyncio.set_event_loop(self._loop)
        self._loop.run_until_complete(self._keep_alive())

    def _run_event_loop_private(self):
        asyncio.set_event_loop(self._loop_private)
        self._loop_private.run_until_complete(self._keep_alive())

    def _start_watch(self, channel: str, symbol: str, coro):
        key = f"{channel}:{symbol}"
        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        self._watch_futures[key] = future
        logger.info(f"Started watching {channel} for {symbol}")

    def _stop_watch(self, channel: str, symbol: str):
        key = f"{channel}:{symbol}"
        future = self._watch_futures.pop(key, None)
        if future:
            future.cancel()
            logger.info(f"Stopped watching {channel} for {symbol}")

    def _start_watch_private(self, key: str, coro):
        future = asyncio.run_coroutine_threadsafe(coro, self._loop_private)
        self._watch_futures_private[key] = future

    def _stop_watch_private(self, key: str):
        future = self._watch_futures_private.pop(key, None)
        if future:
            future.cancel()

    # ── 私有 WS 仓位推送 ───────────────────────────────────────────────

    async def _watch_positions_loop(self):
        """私有 WS 仓位推送，实时更新 live_positions"""
        while True:
            try:
                positions = await self._ws_private.watch_positions()
                new_live = {}
                for p in positions:
                    info = p.get("info", {})
                    inst_type = info.get("instType", "USDT-FUTURES")
                    inst_id = info.get("instId", p.get("symbol", ""))
                    hold_side = info.get("holdSide", p.get("side", "long"))
                    total = float(info.get("total", p.get("contracts", 0) or 0))
                    if total > 0:
                        key = f"{inst_type}:{inst_id}:{hold_side}"
                        new_live[key] = {
                            **info,
                            "_product_type": inst_type,
                            "_symbol": inst_id,
                        }
                self.live_positions = new_live
                # Position updates logged only when positions change (handled by monitor)
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"watch_positions error: {e}")
                await asyncio.sleep(1)

    def connect_to_websocket(self, is_public: bool = True):
        self._ws = self._create_ws_client()
        self._loop = asyncio.new_event_loop()  # respects WindowsSelectorEventLoopPolicy
        self._thread = Thread(target=self._run_event_loop, daemon=True)
        self._thread.start()

        # Subscribe pre-configured tokens
        for token in self.tokens:
            clean = token.replace("USDT", "") if token.endswith("USDT") else token
            symbol = self._to_ccxt_symbol(clean)
            if is_public:
                self._start_watch("ticker", symbol, self._watch_ticker(symbol))
            else:
                self._start_watch("orders", symbol, self._watch_orders(symbol))

        # Subscribe candle streams
        for token in self.candle_5m_tokens:
            clean = token.replace("USDT", "") if token.endswith("USDT") else token
            symbol = self._to_ccxt_symbol(clean)
            self._start_watch("ohlcv_5m", symbol, self._watch_ohlcv(symbol, "5m"))

        for token in self.candle_1m_tokens:
            clean = token.replace("USDT", "") if token.endswith("USDT") else token
            symbol = self._to_ccxt_symbol(clean)
            self._start_watch("ohlcv_1m", symbol, self._watch_ohlcv(symbol, "1m"))

        for token in self.candle_1h_tokens:
            clean = token.replace("USDT", "") if token.endswith("USDT") else token
            symbol = self._to_ccxt_symbol(clean)
            self._start_watch("ohlcv_1h", symbol, self._watch_ohlcv(symbol, "1h"))

        # Re-subscribe already-registered subscribed_tokens (if set before connect)
        for token in list(self.subscribed_tokens):
            symbol = self._to_ccxt_symbol(token)
            self._start_watch("ticker", symbol, self._watch_ticker(symbol))

        logger.info(
            f"Connected to {'public' if is_public else 'private'} "
            f"{'spot' if self.is_spot else 'futures'} websocket"
        )
        logger.info(
            f"Connection opened for {'spot' if self.is_spot else 'futures'} websocket"
        )
        return self

    def connect_private(self, sim: bool = False):
        """启动私有 WS（认证，仓位推送）。sim=True 时跳过（模拟盘不支持）"""
        if sim:
            logger.info("connect_private: sim=True，跳过私有 WS")
            return self
        if not self.api_key:
            logger.warning("connect_private: api_key 未设置，跳过私有 WS")
            return self
        config: dict[str, Any] = {
            "apiKey": self.api_key,
            "secret": self.api_secret_key,
            "password": self.passphrase,
            "options": {"defaultType": "swap"},
        }
        self._ws_private = BitgetWs(config)
        self._loop_private = asyncio.new_event_loop()
        self._thread_private = Thread(target=self._run_event_loop_private, daemon=True)
        self._thread_private.start()
        self._start_watch_private("positions", self._watch_positions_loop())
        logger.info("Connected to private futures websocket (positions channel)")
        return self

    def futures_ticker_subscriber(
        self,
        token: str,
        subscription: Literal["subscribe", "unsubscribe"] = "subscribe",
    ):
        if token.endswith("USDT"):
            token = token.replace("USDT", "")
        symbol = self._to_ccxt_symbol(token)

        if subscription == "subscribe":
            if token not in self.subscribed_tokens:
                self.subscribed_tokens.append(token)
            self._start_watch("ticker", symbol, self._watch_ticker(symbol))
            logger.info(f"Subscribing to token: {token}")
        elif subscription == "unsubscribe":
            if token in self.subscribed_tokens:
                self.subscribed_tokens.remove(token)
            self._stop_watch("ticker", symbol)
            logger.info(f"Unsubscribing from token: {token}")

    def candles_subscriber(
        self,
        token: str,
        timeframe: str = "5m",
        subscription: Literal["subscribe", "unsubscribe"] = "subscribe",
    ):
        """订阅/取消订阅 K 线流，数据存入 historical_candles[token]"""
        if token.endswith("USDT"):
            token = token.replace("USDT", "")
        symbol = self._to_ccxt_symbol(token)
        channel = f"ohlcv_{timeframe}"

        if subscription == "subscribe":
            self._start_watch(channel, symbol, self._watch_ohlcv(symbol, timeframe))
            logger.info(f"Subscribed candles {timeframe} for {token}")
        else:
            self._stop_watch(channel, symbol)
            logger.info(f"Unsubscribed candles {timeframe} for {token}")

    def set_on_candle_closed(self, callback: Callable[[str, list[dict]], None]) -> None:
        """Register a callback for when a 1H candle closes.
        Signature: callback(token: str, candles: list[dict])"""
        self._on_candle_closed = callback

    def set_on_candle_closed_15m(
        self, callback: Callable[[str, list[dict]], None]
    ) -> None:
        """Register a callback for when a 15m candle closes."""
        self._on_candle_closed_15m = callback

    def get_candles(self, token: str, timeframe: str = "1h") -> list[dict]:
        """获取指定 token 的 K 线 buffer（thread-safe 快照）"""
        if token.endswith("USDT"):
            token = token.replace("USDT", "")
        if timeframe == "15m":
            return list(self.historical_candles_15m.get(token, []))
        return list(self.historical_candles.get(token, []))

    def subscriber(self):
        for token in self.tokens:
            clean = token.replace("USDT", "") if token.endswith("USDT") else token
            symbol = self._to_ccxt_symbol(clean)
            self._start_watch("ticker", symbol, self._watch_ticker(symbol))

    async def close(self):
        for future in self._watch_futures.values():
            future.cancel()
        self._watch_futures.clear()
        if self._ws:
            await self._ws.close()
        for future in self._watch_futures_private.values():
            future.cancel()
        self._watch_futures_private.clear()
        if self._ws_private:
            await self._ws_private.close()


if __name__ == "__main__":
    bitget_websocket_connector = BitgetWebsocketConnector(
        is_need_login=False,
        is_public=True,
        is_spot=False,
        candle_1m_tokens=["BTC", "ETH"],
    ).connect_to_websocket(is_public=True)
    bitget_websocket_connector.futures_ticker_subscriber(
        token="BTC", subscription="subscribe"
    )
    while True:
        time.sleep(1)
        print(bitget_websocket_connector.token_last_prices)
