"""
Futures Position Monitor — core service logic.

Responsibilities:
    1. Poll Bitget for open futures positions (every POSITION_POLL_INTERVAL seconds).
    2. Keep WebSocket ticker subscriptions in sync with current positions.
    3. Continuously evaluate trailing stop-loss on every position (every STOP_LOSS_CHECK_INTERVAL seconds).
    4. Execute add-on and close-position actions locally through Bitget.
    5. Persist stop-loss state in local SQLite and send Telegram notifications.
"""

import json
import logging
import os
import time
import threading
from typing import Any, Optional
from datetime import datetime, timezone

from bitget_connector.models import PositionInfo
from database.sqlite_store import SqliteKVClient
from bitget_connector.connector import BitgetConnector
from bitget_connector.futures_api import BitgetFuturesApi
from bitget_connector.websocket import BitgetWebsocketConnector
from bitget_connector.models import WebSocketTickerModel, WebSocketFuturesTickerModel
from futures_monitor.config import FuturesMonitorConfig
from futures_monitor.notifications import NotificationService, format_price
from futures_monitor.strategy import EMAStrategy, SignalResult

logger = logging.getLogger(__name__)


class PositionMonitor:
    """Monitors futures positions and manages trailing stop-loss."""

    def __init__(
        self,
        config: FuturesMonitorConfig,
        websocket: BitgetWebsocketConnector,
    ) -> None:
        self.config = config
        self.websocket = websocket
        self.notification = NotificationService(config)
        try:
            self.dynamo = SqliteKVClient(db_path=config.sqlite_db_path)
        except Exception as e:
            logger.error(f"Failed to initialize SQLite KV client: {e}")
            self.dynamo = None
        self.bitget = BitgetFuturesApi(
            api_key=config.bitget_api_key,
            secret_key=config.bitget_secret_key,
            passphrase=config.bitget_password,
        )
        # Connector for strategy order execution (REST, with precision handling)
        self.connector = BitgetConnector(
            api_key=config.bitget_api_key,
            api_secret=config.bitget_secret_key,
            passphrase=config.bitget_password,
        )

        # Mutable state — protected by _pos_lock
        self._pos_lock = threading.Lock()
        self.current_positions: list[PositionInfo] = []
        self.position_stop_loss: dict[str, dict[str, float]] = {}
        self.is_written_stop_loss: dict[str, bool] = {}
        self.is_cancel_pos_profit: dict[str, bool] = {}
        self.close_positions_cache: dict[str, bool] = {}

        # EMA Strategy
        self.strategy = EMAStrategy(config) if config.strategy_enabled else None
        # Cache active_coins.json to avoid disk reads every cycle
        self._active_coins_cache: list[dict] = []
        self._active_coins_mtime: float = 0

        # Register candle-close callback on WebSocket (event-driven, no polling)
        if self.strategy:
            self.websocket.set_on_candle_closed(self._on_candle_closed)
            self.websocket.set_on_candle_closed_15m(self._on_candle_closed_15m)

    # ── Public API ──────────────────────────────────────────────────────

    def start(self) -> None:
        """Start the two background loops as daemon threads."""
        logger.info("Starting PositionMonitor...")
        threading.Thread(target=self._position_sync_loop, daemon=True).start()
        threading.Thread(target=self._stop_loss_loop, daemon=True).start()
        logger.info("PositionMonitor threads started.")

    # ── Loop 1: Position sync ──────────────────────────────────────────

    def _position_sync_loop(self) -> None:
        """Periodically fetch all positions and sync WebSocket subscriptions."""
        logger.info("Position sync loop started")
        self._first_sync = True
        while True:
            try:
                self._sync_positions()
                time.sleep(self.config.position_poll_interval)
            except Exception as e:
                logger.exception(f"Error in position sync loop: {e}")
                time.sleep(self.config.position_poll_interval)

    def _sync_positions(self) -> None:
        """Fetch positions from Bitget and update WebSocket subscriptions."""
        positions = self.bitget.get_all_futures_positions()
        with self._pos_lock:
            self.current_positions = positions
        if positions:
            if self._first_sync:
                logger.info(
                    f"Initial sync: {len(positions)} positions: "
                    f"{[f'{p.symbol} {p.holdSide}' for p in positions]}"
                )
                self._first_sync = False
        else:
            if self._first_sync:
                logger.info("No open positions (initial sync)")
                self._first_sync = False

        # Normalize to base token (e.g. "SOLUSDT" → "SOL") to match WS subscribed_tokens
        new_base_tokens: set[str] = set()
        for position in self.current_positions:
            symbol = position.symbol  # e.g. "SOLUSDT"
            base = symbol.replace("USDT", "") if symbol.endswith("USDT") else symbol
            new_base_tokens.add(base)
            # Subscribe to ticker if not already subscribed
            if base not in self.websocket.subscribed_tokens:
                self.websocket.futures_ticker_subscriber(base)
                self.is_cancel_pos_profit[symbol] = True
                logger.info(f"Subscribed ticker for new position: {base} ({symbol})")
            # Initialize stop-loss tracking if needed
            if symbol not in self.position_stop_loss:
                self.position_stop_loss[symbol] = {
                    "stop_win_price": 0.0,
                    "current_price": 0.0,
                    "stop_win_rate": 0.0,
                }

        # Unsubscribe base tokens that no longer have positions
        stale_tokens = [
            t for t in self.websocket.subscribed_tokens if t not in new_base_tokens
        ]
        for base in stale_tokens:
            symbol = f"{base}USDT"
            self._notify_position_closed(symbol)
            self.websocket.futures_ticker_subscriber(base, "unsubscribe")
            self.position_stop_loss[symbol] = {
                "stop_win_price": 0.0,
                "current_price": 0.0,
                "stop_win_rate": 0.0,
            }
            self.is_cancel_pos_profit[symbol] = True
            self.websocket.token_last_prices[symbol] = None
            logger.info(f"Unsubscribed stale token: {base}")

    # ── Loop 2: Stop-loss check (event-driven via ticker queue) ──────

    def _stop_loss_loop(self) -> None:
        """Consume ticker price updates from WebSocket queue and evaluate stop-loss.
        Blocks on queue.get() — only wakes when a new price arrives."""
        logger.info("Stop-loss loop started (queue-driven)")
        ticker_queue = self.websocket.ticker_queue
        tick_counts: dict[str, int] = {}  # per-token tick counter
        max_ticks = max(int(self.config.log_interval / 0.5), 100)
        restored = False

        while True:
            try:
                # Block until a ticker update arrives (timeout for periodic log)
                try:
                    token, current_price = ticker_queue.get(timeout=30)
                except Exception:
                    continue

                # Find matching position
                position = self._get_position_by_symbol(token)
                if position is None:
                    continue

                # Restore SL on first tick for a position (positions are loaded by then)
                if not restored:
                    self._restore_all_stop_loss()
                    restored = True

                threshold = self.config.stop_loss_threshold
                prev = self.position_stop_loss.get(token, {})
                prev_stop_price = prev.get("stop_win_price", 0.0)

                price_change = (
                    current_price - position.openPriceAvg
                ) / position.openPriceAvg

                # Periodic logging — log ticker + stop-loss state (per-token counter)
                tc = tick_counts.get(token, 0)
                if tc >= max_ticks:
                    logger.info(
                        f"[{token}] ticker={current_price} open={position.openPriceAvg:.2f} "
                        f"change={price_change:.4f} stop={prev_stop_price} "
                        f"side={position.holdSide} threshold={threshold}"
                    )
                    self.is_written_stop_loss[token] = False
                    tc = 0
                tick_counts[token] = tc + 1

                # Evaluate based on hold side
                if position.holdSide == "long":
                    result = self._handle_long_position(
                        position,
                        token,
                        current_price,
                        price_change,
                        threshold,
                        prev_stop_price,
                    )
                else:
                    result = self._handle_short_position(
                        position,
                        token,
                        current_price,
                        price_change,
                        threshold,
                        prev_stop_price,
                    )

                if result is None:
                    continue

                new_stop_loss, stop_win_rate = result
                self._persist_stop_loss(
                    token, position, current_price, new_stop_loss, stop_win_rate
                )

            except Exception as e:
                logger.exception(f"Error in stop-loss loop: {e}")
                time.sleep(5)

    def _get_position_by_symbol(self, symbol: str) -> PositionInfo | None:
        """Find position for a symbol from current positions snapshot."""
        with self._pos_lock:
            for pos in self.current_positions:
                if pos.symbol == symbol:
                    return pos
        return None

    def _restore_all_stop_loss(self) -> None:
        """Restore trailing stop-loss state from position's stopLoss field.
        - If stopLoss is set: use it as the current trailing stop (already profitable >1%)
        - If empty: price hasn't hit threshold yet, start fresh (handler will set it when >1%)
        """
        with self._pos_lock:
            positions = list(self.current_positions)
        for position in positions:
            token = position.symbol
            sl = float(position.stopLoss) if position.stopLoss else 0.0
            if sl:
                stop_win_rate = (
                    (sl - position.openPriceAvg) / position.openPriceAvg
                    if position.holdSide == "long"
                    else (position.openPriceAvg - sl) / position.openPriceAvg
                )
                self.position_stop_loss[token] = {
                    "stop_win_price": sl,
                    "current_price": position.markPrice,
                    "stop_win_rate": stop_win_rate,
                }
                logger.info(
                    f"[{token}] Restored trailing SL={sl} "
                    f"(open={position.openPriceAvg}, rate={stop_win_rate:.4f})"
                )
            else:
                # No SL set — place a default SL at entry price (break-even protection)
                if position.holdSide == "long":
                    default_sl = position.openPriceAvg * (
                        1 - self.config.stop_loss_threshold
                    )
                else:
                    default_sl = position.openPriceAvg * (
                        1 + self.config.stop_loss_threshold
                    )
                self.position_stop_loss[token] = {
                    "stop_win_price": 0.0,
                    "current_price": position.markPrice,
                    "stop_win_rate": 0.0,
                }
                try:
                    self._set_stop_loss(token, default_sl, position.holdSide)
                    logger.info(
                        f"[{token}] No SL set, placed default SL={default_sl:.2f} "
                        f"({self.config.stop_loss_threshold:.0%} from entry {position.openPriceAvg:.2f})"
                    )
                except Exception as e:
                    logger.warning(f"[{token}] Failed to set default SL: {e}")

    # ── Position handlers ──────────────────────────────────────────────

    def _handle_long_position(
        self,
        position: PositionInfo,
        token: str,
        current_price: float,
        price_change: float,
        threshold: float,
        prev_stop_price: float,
    ) -> Optional[tuple[float, float]]:
        if price_change > threshold:
            new_stop_loss = current_price * (1 - threshold)
            if prev_stop_price and new_stop_loss <= prev_stop_price:
                return None
            logger.info(
                f"[{token}] Long: updating stop-loss, price_change={price_change:.4f}"
            )
            self._set_stop_loss(token, new_stop_loss, position.holdSide)
            self._maybe_close_position(position, price_change)
            stop_win_rate = (
                new_stop_loss - position.openPriceAvg
            ) / position.openPriceAvg
            return new_stop_loss, stop_win_rate
        elif price_change <= -threshold:
            self._maybe_add_on_position(position, price_change)
            return None
        return None

    def _handle_short_position(
        self,
        position: PositionInfo,
        token: str,
        current_price: float,
        price_change: float,
        threshold: float,
        prev_stop_price: float,
    ) -> Optional[tuple[float, float]]:
        if price_change < -threshold:
            new_stop_loss = current_price * (1 + threshold)
            if prev_stop_price and new_stop_loss >= prev_stop_price:
                return None
            logger.info(
                f"[{token}] Short: updating stop-loss, price_change={price_change:.4f}"
            )
            self._set_stop_loss(token, new_stop_loss, position.holdSide)
            self._maybe_close_position(position, price_change)
            stop_win_rate = (
                new_stop_loss - position.openPriceAvg
            ) / position.openPriceAvg
            return new_stop_loss, stop_win_rate
        elif price_change >= threshold:
            self._maybe_add_on_position(position, price_change)
            return None
        return None

    # ── Stop-loss execution ────────────────────────────────────────────

    def _set_stop_loss(self, token: str, stop_loss: float, hold_side: str) -> None:
        """Set stop-loss on Bitget with retry and v1 fallback."""
        max_attempts = 5
        for attempt in range(max_attempts):
            try:
                self.bitget.set_position_stop_loss_for_futures_v2(
                    token=token, preset_stop_loss=stop_loss, hold_side=hold_side
                )
                return
            except Exception as e:
                if "43023" in str(e):
                    logger.info(f"Position already closed for {token}")
                    with self._pos_lock:
                        self.current_positions = [
                            p for p in self.current_positions if p.symbol != token
                        ]
                    return
                logger.error(f"Attempt {attempt + 1} set stop-loss failed: {e}")
                time.sleep(1)

        logger.info(f"Falling back to V1 stop-loss for {token}")
        self.bitget.set_position_stop_loss_for_futures(
            token=token.upper(), preset_stop_loss=stop_loss, hold_side=hold_side
        )

    # ── Position execution ─────────────────────────────────────────────

    def _maybe_add_on_position(
        self, position: PositionInfo, price_change: float
    ) -> None:
        """Add to the current position directly through Bitget."""
        return  # Disable add-on for now due to risk concerns
        try:
            pk = self._idempotency_key(position, price_change)
            if self._is_already_processed(pk, position):
                return
            size = position.available
            if size <= 0:
                logger.info(f"Skip add-on for {position.symbol}: no available size")
                return

            self.bitget.place_market_order(
                token=position.symbol.upper(),
                side=self._open_side_for_hold_side(position.holdSide),
                trade_side="open",
                size=size,
                margin_mode=position.marginMode,
            )
            self._mark_position_action_processed(pk, position, "Add-on position")
        except Exception as e:
            logger.exception(f"Error in add-on position: {e}")

    def _maybe_close_position(
        self, position: PositionInfo, price_change: float
    ) -> None:
        """Close all or part of the position directly through Bitget."""
        try:
            pk = self._idempotency_key(position, price_change)
            if self._is_already_processed(pk, position):
                return

            if position.marginSize > self.config.margin_threshold:
                size = position.available / 2
                if size <= 0:
                    logger.info(
                        f"Skip partial close for {position.symbol}: no available size"
                    )
                    return
                self.bitget.place_market_order(
                    token=position.symbol.upper(),
                    side=self._close_side_for_hold_side(position.holdSide),
                    trade_side="close",
                    size=size,
                    margin_mode=position.marginMode,
                )
                action = "Partial close"
            else:
                self.bitget.close_position(
                    token=position.symbol.upper(),
                    hold_side=position.holdSide,
                )
                action = "Close position"

            self._mark_position_action_processed(pk, position, action)
        except Exception as e:
            logger.exception(f"Error in close position: {e}")

    # ── Helpers ────────────────────────────────────────────────────────

    def _idempotency_key(self, position: PositionInfo, price_change: float) -> str:
        int_change = int(price_change * 100)
        return f"{position.cTime}_{position.symbol}_{int_change}"

    def _is_already_processed(self, pk: str, position: PositionInfo) -> bool:
        cached = self.close_positions_cache.get(pk)
        if cached:
            return True
        if cached is None:
            dynamo_data = self._safe_read_dynamo_data(
                pk=pk,
                sk=str(position.cTime),
                context="already_processed_check",
            )
            if dynamo_data:
                self.close_positions_cache[pk] = True
                return True
        return False

    def _restore_stop_loss_from_dynamo(
        self, token: str, position: PositionInfo
    ) -> None:
        dynamo_data = self._safe_read_dynamo_data(
            pk=token,
            sk=str(position.cTime),
            context="restore_stop_loss",
        )
        if dynamo_data:
            stored = dynamo_data[0].get("data", {})
            self.position_stop_loss[token] = stored
            logger.info(f"Restored stop-loss from SQLite for {token}: {stored}")
        else:
            self.position_stop_loss[token] = {
                "stop_win_price": 0.0,
                "current_price": 0.0,
                "stop_win_rate": 0.0,
            }

    def _open_side_for_hold_side(self, hold_side: str) -> str:
        """Opening a long = buy, opening a short = sell."""
        return "buy" if hold_side == "long" else "sell"

    def _close_side_for_hold_side(self, hold_side: str) -> str:
        """Bitget v2 place-order: side = position direction, tradeSide = action."""
        return "buy" if hold_side == "long" else "sell"

    def _mark_position_action_processed(
        self, pk: str, position: PositionInfo, action: str
    ) -> None:
        self.close_positions_cache[pk] = True
        self._safe_write_dynamo(
            pk=pk,
            sk=str(position.cTime),
            data={"closed": True},
            context="position_action",
        )
        logger.info(f"{action} executed for {pk}")

    def _safe_write_dynamo(
        self,
        pk: str,
        sk: str,
        data: dict[str, float] | dict[str, bool],
        context: str,
    ) -> bool:
        if self.dynamo is None:
            logger.error(
                f"Skip SQLite write ({context}) because client is unavailable"
            )
            return False
        try:
            self.dynamo.write_data(pk=pk, sk=sk, data=data)
            return True
        except Exception as e:
            logger.error(
                f"Failed to write to SQLite ({context}) for {pk=} {sk=}: {e}"
            )
            return False

    def _safe_read_dynamo_data(
        self,
        pk: str,
        sk: str,
        context: str,
    ) -> list[dict[str, Any]]:
        if self.dynamo is None:
            logger.error(
                f"Skip SQLite read ({context}) because client is unavailable"
            )
            return []
        try:
            result = self.dynamo.read_data_with_pk(pk=pk, sk=sk)
            if result and result.data:
                return result.data
            return []
        except Exception as e:
            logger.error(
                f"Failed to read from SQLite ({context}) for {pk=} {sk=}: {e}"
            )
            return []

    def _persist_stop_loss(
        self,
        token: str,
        position: PositionInfo,
        current_price: float,
        new_stop_loss: float,
        stop_win_rate: float,
    ) -> None:
        self.position_stop_loss[token] = {
            "stop_win_price": new_stop_loss,
            "current_price": current_price,
            "stop_win_rate": stop_win_rate,
        }
        logger.info(f"[{token}] New stop-loss={new_stop_loss}")

        if not self.is_written_stop_loss.get(token):
            is_written = self._safe_write_dynamo(
                pk=token,
                sk=str(position.cTime),
                data=self.position_stop_loss[token],
                context="stop_loss",
            )
            if is_written:
                self.is_written_stop_loss[token] = True
                self.notification.send_position_update(
                    token=token,
                    current_price=current_price,
                    stop_loss_price=new_stop_loss,
                    entry_price=position.openPriceAvg,
                    side=position.holdSide,
                    stop_win_rate=stop_win_rate,
                )

    # ── Position close detection ─────────────────────────────────────────

    def _notify_position_closed(self, symbol: str) -> None:
        """仓位消失时查询历史仓位，发送平仓通知 + 落库完整交易记录。"""
        try:
            history = self.connector.get_history_contract_positions(symbol)
            if not history:
                logger.warning(f"[{symbol}] 仓位已关闭但无历史记录")
                return
            latest = history[0]
            pnl = latest.pnl
            net_profit = latest.net_profit
            result = "盈利" if net_profit > 0 else "亏损"
            msg = (
                f"平仓通知 [{symbol}]\n"
                f"方向: {latest.hold_side}\n"
                f"开仓均价: {latest.open_avg_price}\n"
                f"平仓均价: {latest.close_avg_price}\n"
                f"毛利: {pnl:.4f} USDT\n"
                f"净利: {net_profit:.4f} USDT\n"
                f"资金费: {latest.total_funding:.4f} USDT\n"
                f"手续费: {latest.open_fee + latest.close_fee:.4f} USDT\n"
                f"结果: {result}"
            )
            logger.info(f"[{symbol}] 仓位已平仓: {result} net={net_profit:.4f}")
            self.notification.send_message(msg, subject=f"平仓通知 {symbol}")
            self._persist_closed_position(symbol, latest)
        except Exception as e:
            logger.error(f"[{symbol}] 查询平仓历史失败: {e}")

    def _persist_closed_position(self, symbol: str, latest) -> None:
        """Write full closed-position record to local SQLite for trade history.
        Uses sk='{c_time}_closed' to avoid colliding with trailing-stop records
        stored under sk='{c_time}'. Failure is non-fatal — logged only.
        """
        self._safe_write_dynamo(
            pk=symbol,
            sk=f"{latest.c_time}_closed",
            data={
                "position_id": latest.position_id,
                "hold_side": latest.hold_side,
                "open_avg_price": latest.open_avg_price,
                "close_avg_price": latest.close_avg_price,
                "open_total_pos": latest.open_total_pos,
                "close_total_pos": latest.close_total_pos,
                "pnl": latest.pnl,
                "net_profit": latest.net_profit,
                "total_funding": latest.total_funding,
                "open_fee": latest.open_fee,
                "close_fee": latest.close_fee,
                "c_time": latest.c_time,
                "u_time": latest.u_time,
                "c_time_str": latest.c_time_datetime_str,
                "u_time_str": latest.u_time_datetime_str,
                "result": "profit" if latest.net_profit > 0 else "loss",
            },
            context="closed_position",
        )

    # ── EMA Strategy ────────────────────────────────────────────────────

    def _on_candle_closed(self, token: str, candles: list[dict]) -> None:
        """WebSocket 回调：1H K线收盘。
        For '1h' coins: check EMA crossover signal.
        For 'hmm_15m'/'15m_adaptive' coins: update 1H trend direction (no signal here).
        """
        t0 = time.perf_counter()
        active_tokens = self._get_active_tokens()
        if not any(c.get("token") == token for c in active_tokens):
            return

        strategy_type = self.strategy.get_strategy_type(token)
        logger.info(
            f"[{token}] 1H K线收盘 (type={strategy_type}, candles={len(candles)})"
        )
        try:
            signal = self.strategy.on_candle_closed(token, candles)
            t_signal = time.perf_counter()
            logger.debug(f"[{token}] 1H 策略计算耗时: {(t_signal - t0) * 1000:.0f}ms")
            if signal:
                self._handle_strategy_signal(signal)
                logger.debug(
                    f"[{token}] 1H 信号→下单总耗时: {(time.perf_counter() - t0) * 1000:.0f}ms"
                )
        except Exception as e:
            logger.error(f"[{token}] 信号计算异常: {e}", exc_info=True)

    def _on_candle_closed_15m(self, token: str, candles: list[dict]) -> None:
        """WebSocket 回调：15m K线收盘 (for hmm_15m and 15m_adaptive coins)."""
        t0 = time.perf_counter()
        active_tokens = self._get_active_tokens()
        if not any(c.get("token") == token for c in active_tokens):
            return

        if self.strategy.get_strategy_type(token) not in ("hmm_15m", "15m_adaptive"):
            return

        try:
            signal = self.strategy.on_candle_closed_15m(token, candles)
            t_signal = time.perf_counter()
            logger.debug(f"[{token}] 15m 策略计算耗时: {(t_signal - t0) * 1000:.0f}ms")
            if signal:
                self._handle_strategy_signal(signal)
                logger.debug(
                    f"[{token}] 15m 信号→下单总耗时: {(time.perf_counter() - t0) * 1000:.0f}ms"
                )
        except Exception as e:
            logger.error(f"[{token}] 15m 信号计算异常: {e}", exc_info=True)

    LIMIT_ORDER_TIMEOUT = 900  # 15 minutes
    LIMIT_ORDER_CHECK_INTERVAL = 30  # check every 30s

    def _limit_order_timeout(self, symbol: str, token: str, order_id: str) -> None:
        """Monitor limit order: notify on fill, cancel after 15 min timeout."""
        elapsed = 0
        while elapsed < self.LIMIT_ORDER_TIMEOUT:
            time.sleep(self.LIMIT_ORDER_CHECK_INTERVAL)
            elapsed += self.LIMIT_ORDER_CHECK_INTERVAL
            try:
                open_orders = self.connector.get_open_orders(symbol)
                still_open = any(o.get("orderId") == order_id for o in open_orders)
                if not still_open:
                    pos = self._get_position_for_token(symbol)
                    if pos:
                        logger.info(f"[{token}] Limit order {order_id} filled!")
                        self.notification.send_message(
                            f"✅ [{token}] Maker 挂单已成交\n"
                            f"方向: {pos.holdSide}\n"
                            f"数量: {pos.available}",
                            subject=f"挂单成交 {token}",
                        )
                    else:
                        logger.info(
                            f"[{token}] Limit order {order_id} gone (no position)"
                        )
                    return
            except Exception as e:
                logger.warning(f"[{token}] Limit order check error: {e}")

        # Timeout — cancel
        try:
            open_orders = self.connector.get_open_orders(symbol)
            still_open = any(o.get("orderId") == order_id for o in open_orders)
            if still_open:
                self.connector.cancel_futures_order(symbol, order_id)
                logger.info(f"[{token}] Limit order {order_id} cancelled (timeout 15m)")
                self.notification.send_message(
                    f"⏰ [{token}] Maker 挂单超时取消 (15分钟未成交)",
                    subject=f"挂单取消 {token}",
                )
        except Exception as e:
            logger.warning(f"[{token}] Limit order timeout cancel failed: {e}")

    def _get_active_tokens(self) -> list[dict]:
        """从 active_coins.json 读取活跃币种（带 mtime 缓存，避免频繁磁盘读取）"""
        active_coins_path = os.path.join(os.path.dirname(__file__), "active_coins.json")
        try:
            mtime = os.path.getmtime(active_coins_path)
            if mtime > self._active_coins_mtime:
                with open(active_coins_path) as f:
                    data = json.load(f)
                self._active_coins_cache = data.get("coins", [])
                self._active_coins_mtime = mtime
            return self._active_coins_cache
        except (FileNotFoundError, json.JSONDecodeError, OSError):
            if self._active_coins_cache:
                return self._active_coins_cache
            # fallback single coin
            symbol = self.config.strategy_symbol
            token = symbol.replace("USDT", "")
            return [{"token": token, "symbol": symbol}]

    def _get_position_for_token(self, symbol: str) -> PositionInfo | None:
        """查找当前持仓中是否有该 symbol 的仓位"""
        with self._pos_lock:
            for pos in self.current_positions:
                if pos.symbol.upper() == symbol.upper():
                    return pos
        return None

    def _has_traded_in_24h(self, symbol: str) -> bool:
        """检查该 symbol 在过去 24 小时内是否有已关闭的仓位（Bitget 历史仓位 API）。
        utime 是 Unix 毫秒时间戳，无时区问题。"""
        try:
            history = self.connector.get_history_contract_positions(symbol)
            cutoff = int((datetime.now(timezone.utc).timestamp() - 24 * 3600) * 1000)
            return any(pos.u_time >= cutoff for pos in history)
        except Exception as e:
            logger.warning(f"[{symbol}] 查询历史仓位失败，跳过冷却检查: {e}")
            return False

    def _handle_strategy_signal(self, signal: SignalResult) -> None:
        """
        自动下单逻辑（使用 connector REST API，自动处理精度）：
        1. 检查 24h 冷却（同 token 已交易过 → 跳过）
        2. 检查是否已有同方向持仓 → 跳过
        3. 检查是否有反方向持仓 → 先平仓
        4. 设置杠杆 → 下单（USDT等值，自动精度截断）
        5. 设置止盈止损
        6. 发 Telegram 通知
        """
        token = signal.token
        symbol = f"{token}USDT"
        leverage = self.config.strategy_leverage

        # 1. 24h 冷却检查
        if self._has_traded_in_24h(symbol):
            logger.info(f"[{token}] 24h 内已交易过，跳过信号")
            return

        # 2. 检查已有持仓
        existing = self._get_position_for_token(symbol)
        if existing:
            if existing.holdSide == signal.side:
                logger.info(f"[{token}] 已持有 {signal.side} 仓位，跳过重复信号")
                return
            # 反方向持仓 → 先平仓
            logger.info(
                f"[{token}] 持有 {existing.holdSide} 仓位，信号为 {signal.side}，先平仓"
            )
            try:
                self.connector.close_positions(
                    symbol=symbol,
                    hold_side=existing.holdSide,
                )
                self.notification.send_message(
                    f"[{token}] 平仓 {existing.holdSide} (反向信号触发)",
                    subject=f"平仓通知 {token}",
                )
                time.sleep(2)
            except Exception as e:
                logger.error(f"[{token}] 反向平仓失败: {e}")
                self.notification.send_message(
                    f"[{token}] 反向平仓失败: {e}，跳过开仓",
                    subject=f"平仓失败 {token}",
                )
                return

        # 2. 获取账户余额
        account_info = self.connector.get_futures_account_information()
        if not account_info:
            logger.warning(f"[{token}] 无法获取账户信息")
            return
        equity = float(account_info.usdt_equity)
        available = float(account_info.available)

        # 用总权益计算仓位大小
        position_usdt = equity * self.config.strategy_position_pct

        # 可用余额不足以开仓 → 仅发信号通知
        min_balance = self.config.strategy_min_balance
        if available < min_balance or available < position_usdt:
            direction = "做多" if signal.side == "long" else "做空"
            msg = (
                f"策略信号 [{token} 1H] (仅通知)\n"
                f"{direction} | 模式: {signal.mode}\n"
                f"入场价: {format_price(signal.entry_price)}\n"
                f"止损: {format_price(signal.sl_price)}\n"
                f"止盈: {format_price(signal.tp_price)}\n"
                f"ADX: {signal.adx:.1f} | ATR: {format_price(signal.atr)}\n"
                f"可用: {available:.1f} USDT | 需要: {position_usdt:.1f} USDT\n"
                f"未自动开仓，请手动操作"
            )
            logger.warning(
                f"[{token}] 可用余额 {available:.1f} 不足 (需 {position_usdt:.1f}, 最低 {min_balance})，仅发信号通知"
            )
            self.notification.send_message(msg, subject=f"策略信号(仅通知) {token}")
            return
        order_side = "buy" if signal.side == "long" else "sell"

        # 3. 下单 (margin mode + leverage 已在 subscribe 时设置)
        try:
            if signal.order_type == "limit":
                # Maker order: place limit at signal entry price
                self.connector.place_futures_order(
                    symbol=symbol,
                    trade_side="open",
                    side=order_side,
                    order_type="limit",
                    usdt_base_amount=position_usdt,
                    leverage=leverage,
                    current_price=signal.entry_price,
                )
                order_id = getattr(self.connector, "_last_order_id", "")
                if order_id:
                    # Schedule timeout cancel in background (15 min)
                    threading.Thread(
                        target=self._limit_order_timeout,
                        args=(symbol, token, order_id),
                        daemon=True,
                    ).start()
            else:
                self.connector.place_futures_order(
                    symbol=symbol,
                    trade_side="open",
                    side=order_side,
                    usdt_base_amount=position_usdt,
                    leverage=leverage,
                    current_price=signal.entry_price,
                )
            order_tag = "limit(maker)" if signal.order_type == "limit" else "market"
            logger.info(
                f"[{token}] 开仓成功: {signal.side} {order_tag} "
                f"usdt={position_usdt:.2f} x{leverage}"
            )
        except Exception as e:
            logger.exception(f"[{token}] 开仓失败: {e}")
            self.notification.send_message(
                f"[{token}] 开仓失败: {e}",
                subject=f"开仓失败 {token}",
            )
            return

        # 5. 设置止损 + 止盈
        try:
            self.connector.set_pos_tp_sl(
                symbol=symbol,
                hold_side=signal.side,
                trigger_price=signal.sl_price,
                plan_type="pos_loss",
            )
            logger.info(f"[{token}] 止损已设置: {signal.sl_price}")
        except Exception as e:
            logger.warning(f"[{token}] 设置止损失败: {e}")

        try:
            self.connector.set_pos_tp_sl(
                symbol=symbol,
                hold_side=signal.side,
                trigger_price=signal.tp_price,
                plan_type="pos_profit",
            )
            logger.info(f"[{token}] 止盈已设置: {signal.tp_price}")
        except Exception as e:
            logger.warning(f"[{token}] 设置止盈失败: {e}")

        # 6. 立即刷新持仓（不等 60 秒轮询）
        try:
            self._sync_positions()
            logger.info(f"[{token}] 开仓后持仓已刷新")
        except Exception as e:
            logger.warning(f"[{token}] 开仓后刷新持仓失败: {e}")

        # 7. 发送 Telegram 通知
        direction = "做多" if signal.side == "long" else "做空"
        strategy_type = self.strategy.get_strategy_type(token)
        if signal.order_type == "limit":
            tf_label = "15m"
            order_label = "Maker 限价挂单"
        else:
            tf_label = "1H"
            order_label = "Market 市价成交"
        msg = (
            f"📊 策略开仓 [{token} {tf_label}]\n"
            f"{direction} | {order_label}\n"
            f"入场价: {format_price(signal.entry_price)}\n"
            f"止损: {format_price(signal.sl_price)}\n"
            f"止盈: {format_price(signal.tp_price)}\n"
            f"仓位: {position_usdt:.1f} USDT x{leverage}\n"
            f"原因: {signal.reason}\n"
            f"策略: {strategy_type}"
        )
        self.notification.send_message(msg, subject=f"策略开仓 {token}")
