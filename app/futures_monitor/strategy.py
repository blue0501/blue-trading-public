"""
EMA + ADX 双模式趋势策略 (v2)

支持两种策略模式（per-coin 配置 strategy_type）：
  1. "1h"      — 原始策略：1H EMA 三线排列交叉入场 (taker 单)
  2. "hmm_15m" — 升级策略：HMM 状态过滤 + 1H EMA 定方向 + 15m MACD 回调入场 (maker 单)

同一个币只有一个仓位，不会并行开仓。
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import pandas as pd

if TYPE_CHECKING:
    from futures_monitor.config import FuturesMonitorConfig

logger = logging.getLogger(__name__)

CONFIG_PATH = os.path.join(os.path.dirname(__file__), "strategy_config.json")
ACTIVE_COINS_PATH = os.path.join(os.path.dirname(__file__), "active_coins.json")


@dataclass
class SignalResult:
    token: str
    side: Literal["long", "short"]
    mode: Literal["TREND", "RANGE"]
    entry_price: float
    sl_price: float
    tp_price: float
    atr: float
    adx: float
    timestamp: int
    reason: str
    order_type: Literal["market", "limit"] = "market"


class EMAStrategy:
    """
    EMA 三线排列 + ADX 趋势过滤策略 (v2)。

    strategy_type="1h":
      1H EMA 交叉信号 → market order (原始逻辑)

    strategy_type="hmm_15m":
      1H EMA 确定趋势方向 → HMM 确认状态 → 15m MACD 回调入场 → limit order
    """

    def __init__(self, config: FuturesMonitorConfig) -> None:
        self.config = config
        self.ATR_PERIOD: int = 14
        self.MIN_CANDLES: int = 100
        self._config_mtime: float = 0
        self._active_coins_mtime: float = 0
        self._token_params: dict[str, dict] = {}
        self._default_params: dict = {}
        self._load_default_params()
        self._load_active_coins()

        # ── HMM+15m state tracking ─────────────────────────────────
        # Per-token 1H trend direction: 1=bull, -1=bear, 0=neutral
        self._1h_trend: dict[str, int] = {}
        # Per-token HMM regime: 1=bull, -1=bear, 0=neutral
        self._hmm_regime: dict[str, int] = {}
        # Per-token HMM detectors (lazy-loaded)
        self._hmm_detectors: dict = {}

    # ── Config loading ─────────────────────────────────────────────

    def _load_default_params(self) -> None:
        try:
            mtime = os.path.getmtime(CONFIG_PATH)
            if mtime <= self._config_mtime:
                return
            with open(CONFIG_PATH) as f:
                cfg = json.load(f)
            self._default_params = {
                "ema_s": int(cfg.get("ema_s", getattr(self.config, "ema_s", 13))),
                "ema_m": int(cfg.get("ema_m", getattr(self.config, "ema_m", 34))),
                "ema_l": int(cfg.get("ema_l", getattr(self.config, "ema_l", 55))),
                "atr_sl_mult": float(
                    cfg.get("atr_sl_mult", getattr(self.config, "atr_sl_mult", 2.0))
                ),
                "atr_tp_mult": float(
                    cfg.get("atr_tp_mult", getattr(self.config, "atr_tp_mult", 3.5))
                ),
                "adx_trend": float(
                    cfg.get("adx_trend", getattr(self.config, "adx_trend", 25.0))
                ),
                "adx_range": float(
                    cfg.get("adx_range", getattr(self.config, "adx_range", 20.0))
                ),
            }
            self._config_mtime = mtime
            logger.info(
                f"[hot-reload] Default params: "
                f"EMA({self._default_params['ema_s']}/{self._default_params['ema_m']}/{self._default_params['ema_l']}) "
                f"ATR\u00d7{self._default_params['atr_sl_mult']}/{self._default_params['atr_tp_mult']} "
                f"ADX>{self._default_params['adx_trend']}"
            )
        except FileNotFoundError:
            if not self._default_params:
                self._default_params = {
                    "ema_s": int(getattr(self.config, "ema_s", 13)),
                    "ema_m": int(getattr(self.config, "ema_m", 34)),
                    "ema_l": int(getattr(self.config, "ema_l", 55)),
                    "atr_sl_mult": float(getattr(self.config, "atr_sl_mult", 2.0)),
                    "atr_tp_mult": float(getattr(self.config, "atr_tp_mult", 3.5)),
                    "adx_trend": float(getattr(self.config, "adx_trend", 25.0)),
                    "adx_range": float(getattr(self.config, "adx_range", 20.0)),
                }
        except Exception as e:
            logger.warning(f"[hot-reload] Failed to load strategy_config.json: {e}")

    def _load_active_coins(self) -> None:
        try:
            mtime = os.path.getmtime(ACTIVE_COINS_PATH)
            if mtime <= self._active_coins_mtime:
                return
            with open(ACTIVE_COINS_PATH) as f:
                active = json.load(f)
            new_params: dict[str, dict] = {}
            for coin in active.get("coins", []):
                token = coin.get("token", "")
                if not token:
                    continue
                new_params[token] = {
                    "ema_s": int(
                        coin.get("ema_s", self._default_params.get("ema_s", 13))
                    ),
                    "ema_m": int(
                        coin.get("ema_m", self._default_params.get("ema_m", 34))
                    ),
                    "ema_l": int(
                        coin.get("ema_l", self._default_params.get("ema_l", 55))
                    ),
                    "atr_sl_mult": float(
                        coin.get(
                            "atr_sl_mult",
                            self._default_params.get("atr_sl_mult", 2.0),
                        )
                    ),
                    "atr_tp_mult": float(
                        coin.get(
                            "atr_tp_mult",
                            self._default_params.get("atr_tp_mult", 3.5),
                        )
                    ),
                    "adx_trend": float(
                        coin.get(
                            "adx_trend",
                            self._default_params.get("adx_trend", 25.0),
                        )
                    ),
                    "adx_range": float(
                        coin.get(
                            "adx_range",
                            self._default_params.get("adx_range", 20.0),
                        )
                    ),
                    "strategy_type": coin.get("strategy_type", "1h"),
                }
            self._token_params = new_params
            self._active_coins_mtime = mtime
            # Clear HMM detector cache so new models are loaded from disk
            if self._hmm_detectors:
                logger.info(
                    f"[hot-reload] HMM 缓存已清除，将从磁盘重新加载: {list(self._hmm_detectors.keys())}"
                )
                self._hmm_detectors.clear()
            types = {}
            for t, p in new_params.items():
                st = p["strategy_type"]
                types.setdefault(st, []).append(t)
            logger.info(f"[hot-reload] Loaded per-token params: {types}")
        except Exception:
            pass

    def _get_params(self, token: str) -> dict:
        return self._token_params.get(token, self._default_params)

    def get_strategy_type(self, token: str) -> str:
        """Get strategy type for a token: '1h', 'hmm_15m', or '15m_adaptive'."""
        return self._get_params(token).get("strategy_type", "1h")

    # ── Public API: 1H candle closed ───────────────────────────────

    def on_candle_closed(self, token: str, candles: list[dict]) -> SignalResult | None:
        """
        1H K 线收盘回调。

        For "1h" coins: check EMA crossover signal (original logic).
        For "hmm_15m" coins: update 1H trend direction + HMM regime (no signal here).
        """
        self._load_default_params()
        self._load_active_coins()

        if len(candles) < self.MIN_CANDLES:
            return None

        try:
            params = self._get_params(token)
            df = self._build_df(candles)
            df = self._calc_indicators(df, params)
            strategy_type = params.get("strategy_type", "1h")

            if strategy_type == "hmm_15m":
                # Update 1H trend direction (no trade signal from 1H)
                self._update_1h_trend(token, df, params)
                self._update_hmm_regime(token, df)
                return None
            elif strategy_type == "15m_adaptive":
                # Update 1H trend direction only (signals come from 15m)
                self._update_1h_trend(token, df, params)
                return None
            else:
                # Original 1H strategy
                return self._get_signal_1h(df, token, params)
        except Exception as e:
            logger.error(f"[{token}] 策略计算异常: {e}", exc_info=True)
            return None

    # ── Public API: 15m candle closed ──────────────────────────────

    def on_candle_closed_15m(
        self, token: str, candles: list[dict]
    ) -> SignalResult | None:
        """
        15m K 线收盘回调 (for hmm_15m and 15m_adaptive coins).

        hmm_15m: HMM regime + 1H trend + 15m MACD pullback
        15m_adaptive: ADX regime switch → trend (MACD) or MR (RSI+BB)
        """
        params = self._get_params(token)
        strategy_type = params.get("strategy_type")

        if strategy_type not in ("hmm_15m", "15m_adaptive"):
            return None

        if len(candles) < 200:
            return None

        try:
            df = self._build_df(candles)

            if strategy_type == "15m_adaptive":
                df = self._calc_indicators_adaptive(df, params)
                return self._get_signal_adaptive(df, token, params)

            df = self._calc_indicators_15m(df, params)
            return self._get_signal_15m(df, token, params)
        except Exception as e:
            logger.error(f"[{token}] 15m 策略计算异常: {e}", exc_info=True)
            return None

    # ── 1H trend tracking (for hmm_15m coins) ─────────────────────

    def _update_1h_trend(self, token: str, df: pd.DataFrame, params: dict) -> None:
        """Update the 1H EMA trend direction for a token."""
        if len(df) < 3:
            return
        last = df.iloc[-2]
        adx_val = float(last["adx"])
        adx_trend = params["adx_trend"]

        if adx_val > adx_trend and last["ema_s"] > last["ema_m"] > last["ema_l"]:
            self._1h_trend[token] = 1
        elif adx_val > adx_trend and last["ema_s"] < last["ema_m"] < last["ema_l"]:
            self._1h_trend[token] = -1
        else:
            self._1h_trend[token] = 0

        logger.debug(f"[{token}] 1H trend={self._1h_trend[token]}, ADX={adx_val:.1f}")

    def _update_hmm_regime(self, token: str, df: pd.DataFrame) -> None:
        """Update HMM regime prediction for a token using 1H data (per-token model)."""
        try:
            if token not in self._hmm_detectors:
                from futures_monitor.hmm_regime import MarketRegimeDetector

                detector = MarketRegimeDetector(token=token)
                if detector.load():
                    logger.info(f"[{token}] HMM 模型已从磁盘加载")
                else:
                    logger.info(f"[{token}] No saved HMM model, training...")
                    detector.train(df)
                    detector.save()
                self._hmm_detectors[token] = detector

            regime = self._hmm_detectors[token].predict(df)
            self._hmm_regime[token] = regime
            hmm_label = {1: "bull", -1: "bear", 0: "neutral"}.get(regime, "neutral")
            logger.debug(f"[{token}] HMM regime={hmm_label}({regime})")
        except Exception as e:
            logger.warning(f"[{token}] HMM predict failed: {e}")
            self._hmm_regime[token] = 0

    # ── Signal generation: 1H (original) ──────────────────────────

    def _get_signal_1h(
        self, df: pd.DataFrame, token: str, params: dict
    ) -> SignalResult | None:
        if len(df) < 3:
            return None

        atr_sl_mult = params["atr_sl_mult"]
        atr_tp_mult = params["atr_tp_mult"]
        adx_trend = params["adx_trend"]
        adx_range = params["adx_range"]

        prev = df.iloc[-3]
        last = df.iloc[-2]

        adx_val = float(last["adx"])
        atr_val = float(last["atr"])
        price = float(last["close"])
        ts = int(last["ts"])

        if adx_val > adx_trend:
            bull_now = last["ema_s"] > last["ema_m"] > last["ema_l"]
            bull_prev = prev["ema_s"] > prev["ema_m"] > prev["ema_l"]
            bear_now = last["ema_s"] < last["ema_m"] < last["ema_l"]
            bear_prev = prev["ema_s"] < prev["ema_m"] < prev["ema_l"]

            if bull_now and not bull_prev:
                logger.info(
                    f"[{token}] 多头信号: EMA({params['ema_s']}/{params['ema_m']}/{params['ema_l']}) "
                    f"牛市排列刚形成, ADX={adx_val:.1f}"
                )
                return SignalResult(
                    token=token,
                    side="long",
                    mode="TREND",
                    entry_price=price,
                    sl_price=price - atr_sl_mult * atr_val,
                    tp_price=price + atr_tp_mult * atr_val,
                    atr=atr_val,
                    adx=adx_val,
                    timestamp=ts,
                    reason=f"EMA bull cross, ADX={adx_val:.1f}",
                    order_type="market",
                )

            if bear_now and not bear_prev:
                logger.info(
                    f"[{token}] 空头信号: EMA({params['ema_s']}/{params['ema_m']}/{params['ema_l']}) "
                    f"熊市排列刚形成, ADX={adx_val:.1f}"
                )
                return SignalResult(
                    token=token,
                    side="short",
                    mode="TREND",
                    entry_price=price,
                    sl_price=price + atr_sl_mult * atr_val,
                    tp_price=price - atr_tp_mult * atr_val,
                    atr=atr_val,
                    adx=adx_val,
                    timestamp=ts,
                    reason=f"EMA bear cross, ADX={adx_val:.1f}",
                    order_type="market",
                )

        elif adx_val < adx_range:
            logger.debug(f"[{token}] 震荡模式 ADX={adx_val:.1f}，RSI策略未启用")
        else:
            logger.debug(f"[{token}] 中性区间 ADX={adx_val:.1f}，不开仓")

        return None

    # ── Signal generation: 15m MACD (upgraded) ────────────────────

    def _get_signal_15m(
        self, df: pd.DataFrame, token: str, params: dict
    ) -> SignalResult | None:
        if len(df) < 5:
            return None

        trend = self._1h_trend.get(token, 0)
        hmm = self._hmm_regime.get(token, 0)

        # Layer 1: 1H trend must have direction
        if trend == 0:
            logger.debug(f"[{token}] 15m 过滤: Layer1 1H趋势=neutral, 跳过")
            return None

        # Layer 2: HMM regime must agree with trend direction
        trend_label = "bull" if trend == 1 else "bear"
        hmm_label = {1: "bull", -1: "bear", 0: "neutral"}.get(hmm, "neutral")
        if trend == 1 and hmm != 1:
            logger.debug(
                f"[{token}] 15m 过滤: Layer2 1H={trend_label} vs HMM={hmm_label}, 不一致"
            )
            return None
        if trend == -1 and hmm != -1:
            logger.debug(
                f"[{token}] 15m 过滤: Layer2 1H={trend_label} vs HMM={hmm_label}, 不一致"
            )
            return None

        # Layer 3: 15m MACD pullback entry
        prev = df.iloc[-3]
        last = df.iloc[-2]

        atr_val = float(last["atr"])
        price = float(last["close"])
        ts = int(last["ts"])
        atr_sl_mult = params["atr_sl_mult"]
        atr_tp_mult = params["atr_tp_mult"]

        macd_cross_up = (
            prev["macd_line"] <= prev["macd_signal"]
            and last["macd_line"] > last["macd_signal"]
        )
        macd_cross_down = (
            prev["macd_line"] >= prev["macd_signal"]
            and last["macd_line"] < last["macd_signal"]
        )

        if trend == 1:
            if not macd_cross_up:
                logger.debug(f"[{token}] 15m 过滤: Layer3 无MACD金叉 (1H+HMM=bull)")
                return None
            if last["macd_line"] >= 0:
                logger.debug(f"[{token}] 15m 过滤: Layer3 MACD金叉但MACD>0 (非回调区)")
                return None
            if price <= last["ema200"]:
                logger.debug(
                    f"[{token}] 15m 过滤: Layer3 价格低于EMA200 ({price:.6f} <= {last['ema200']:.6f})"
                )
                return None
            logger.info(f"[{token}] 15m 多头信号: MACD金叉回调, 1H=bull, HMM=bull")
            return SignalResult(
                token=token,
                side="long",
                mode="TREND",
                entry_price=price,
                sl_price=price - atr_sl_mult * atr_val,
                tp_price=price + atr_tp_mult * atr_val,
                atr=atr_val,
                adx=0.0,
                timestamp=ts,
                reason=f"15m MACD pullback long, 1H+HMM bull",
                order_type="limit",
            )

        if trend == -1:
            if not macd_cross_down:
                logger.debug(f"[{token}] 15m 过滤: Layer3 无MACD死叉 (1H+HMM=bear)")
                return None
            if last["macd_line"] <= 0:
                logger.debug(f"[{token}] 15m 过滤: Layer3 MACD死叉但MACD<0 (非回调区)")
                return None
            if price >= last["ema200"]:
                logger.debug(
                    f"[{token}] 15m 过滤: Layer3 价格高于EMA200 ({price:.6f} >= {last['ema200']:.6f})"
                )
                return None
            logger.info(f"[{token}] 15m 空头信号: MACD死叉回调, 1H=bear, HMM=bear")
            return SignalResult(
                token=token,
                side="short",
                mode="TREND",
                entry_price=price,
                sl_price=price + atr_sl_mult * atr_val,
                tp_price=price - atr_tp_mult * atr_val,
                atr=atr_val,
                adx=0.0,
                timestamp=ts,
                reason=f"15m MACD pullback short, 1H+HMM bear",
                order_type="limit",
            )

        return None

    # ── Signal generation: 15m adaptive (trend + MR dual mode) ─────

    # Fixed params from backtest_adaptive.py (literature-backed, not optimized)
    _ADAPTIVE = {
        "adx_trend": 25,
        "adx_range": 20,
        "rsi_buy": 35,
        "rsi_sell": 70,
        "rsi_exit": 50,
        "atr_sl_mult": 2.0,
        "atr_tp_mult": 3.0,
    }

    def _get_signal_adaptive(
        self, df: pd.DataFrame, token: str, params: dict
    ) -> SignalResult | None:
        """15m adaptive: ADX > 25 → trend (MACD pullback), ADX < 20 → MR (RSI+BB)."""
        if len(df) < 5:
            return None

        ap = self._ADAPTIVE
        prev = df.iloc[-3]
        last = df.iloc[-2]

        adx_val = float(last["adx"])
        atr_val = float(last["atr"])
        price = float(last["close"])
        rsi_val = float(last["rsi"])
        ts = int(last["ts"])

        # ── Trend mode (ADX > 25): MACD pullback entry ──
        if adx_val > ap["adx_trend"]:
            trend = self._1h_trend.get(token, 0)
            if trend == 0:
                logger.debug(f"[{token}] 15m-adaptive 趋势模式: 1H trend=neutral, 跳过")
                return None

            macd_cross_up = (
                prev["macd_line"] <= prev["macd_signal"]
                and last["macd_line"] > last["macd_signal"]
            )
            macd_cross_down = (
                prev["macd_line"] >= prev["macd_signal"]
                and last["macd_line"] < last["macd_signal"]
            )

            if trend == 1 and macd_cross_up and last["macd_line"] < 0:
                logger.info(
                    f"[{token}] 15m-adaptive 趋势多头: MACD金叉回调, ADX={adx_val:.1f}"
                )
                return SignalResult(
                    token=token,
                    side="long",
                    mode="TREND",
                    entry_price=price,
                    sl_price=price - ap["atr_sl_mult"] * atr_val,
                    tp_price=price + ap["atr_tp_mult"] * atr_val,
                    atr=atr_val,
                    adx=adx_val,
                    timestamp=ts,
                    reason=f"15m-adaptive trend long, MACD pullback, ADX={adx_val:.0f}",
                    order_type="limit",
                )

            if trend == -1 and macd_cross_down and last["macd_line"] > 0:
                logger.info(
                    f"[{token}] 15m-adaptive 趋势空头: MACD死叉回调, ADX={adx_val:.1f}"
                )
                return SignalResult(
                    token=token,
                    side="short",
                    mode="TREND",
                    entry_price=price,
                    sl_price=price + ap["atr_sl_mult"] * atr_val,
                    tp_price=price - ap["atr_tp_mult"] * atr_val,
                    atr=atr_val,
                    adx=adx_val,
                    timestamp=ts,
                    reason=f"15m-adaptive trend short, MACD pullback, ADX={adx_val:.0f}",
                    order_type="limit",
                )

            logger.debug(
                f"[{token}] 15m-adaptive 趋势模式: 无MACD交叉 (ADX={adx_val:.1f})"
            )
            return None

        # ── Mean-reversion mode (ADX < 20): RSI + BB ──
        if adx_val < ap["adx_range"]:
            bb_lower = float(last["bb_lower"])
            bb_upper = float(last["bb_upper"])
            ema200 = float(last["ema200"])

            if rsi_val < ap["rsi_buy"] and price <= bb_lower and price > ema200:
                logger.info(
                    f"[{token}] 15m-adaptive MR多头: RSI={rsi_val:.0f} BB下轨 ADX={adx_val:.1f}"
                )
                return SignalResult(
                    token=token,
                    side="long",
                    mode="RANGE",
                    entry_price=price,
                    sl_price=price - ap["atr_sl_mult"] * atr_val,
                    tp_price=price + ap["atr_tp_mult"] * atr_val,
                    atr=atr_val,
                    adx=adx_val,
                    timestamp=ts,
                    reason=f"15m-adaptive MR long, RSI={rsi_val:.0f}, ADX={adx_val:.0f}",
                    order_type="limit",
                )

            if rsi_val > ap["rsi_sell"] and price >= bb_upper and price < ema200:
                logger.info(
                    f"[{token}] 15m-adaptive MR空头: RSI={rsi_val:.0f} BB上轨 ADX={adx_val:.1f}"
                )
                return SignalResult(
                    token=token,
                    side="short",
                    mode="RANGE",
                    entry_price=price,
                    sl_price=price + ap["atr_sl_mult"] * atr_val,
                    tp_price=price - ap["atr_tp_mult"] * atr_val,
                    atr=atr_val,
                    adx=adx_val,
                    timestamp=ts,
                    reason=f"15m-adaptive MR short, RSI={rsi_val:.0f}, ADX={adx_val:.0f}",
                    order_type="limit",
                )

            logger.debug(
                f"[{token}] 15m-adaptive MR模式: 无信号 RSI={rsi_val:.0f} ADX={adx_val:.1f}"
            )
            return None

        # Dead zone (20-25): no signal
        logger.debug(f"[{token}] 15m-adaptive: ADX={adx_val:.1f} 在中间区, 不开仓")
        return None

    # ── Indicator calculations ─────────────────────────────────────

    def _build_df(self, candles: list[dict]) -> pd.DataFrame:
        df = pd.DataFrame(candles)
        if "timestamp" in df.columns:
            df = df.rename(columns={"timestamp": "ts"})
        for col in ["open", "high", "low", "close", "volume"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df.sort_values("ts").reset_index(drop=True)
        return df

    def _calc_indicators(self, df: pd.DataFrame, params: dict) -> pd.DataFrame:
        """Calculate EMA, ATR, ADX (for 1H candles)."""
        df["ema_s"] = df["close"].ewm(span=params["ema_s"], adjust=False).mean()
        df["ema_m"] = df["close"].ewm(span=params["ema_m"], adjust=False).mean()
        df["ema_l"] = df["close"].ewm(span=params["ema_l"], adjust=False).mean()

        hl = df["high"] - df["low"]
        hpc = (df["high"] - df["close"].shift(1)).abs()
        lpc = (df["low"] - df["close"].shift(1)).abs()
        tr = pd.concat([hl, hpc, lpc], axis=1).max(axis=1)
        df["atr"] = tr.ewm(span=self.ATR_PERIOD, adjust=False).mean()

        high_diff = df["high"].diff()
        low_diff = -df["low"].diff()
        raw_plus = high_diff.clip(lower=0)
        raw_minus = low_diff.clip(lower=0)
        plus_dm = raw_plus.where(raw_plus > raw_minus, 0)
        minus_dm = raw_minus.where(raw_minus > raw_plus, 0)
        atr14 = tr.ewm(span=14, adjust=False).mean()
        plus_di = 100 * plus_dm.ewm(span=14, adjust=False).mean() / atr14
        minus_di = 100 * minus_dm.ewm(span=14, adjust=False).mean() / atr14
        dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di + 1e-9)
        df["adx"] = dx.ewm(span=14, adjust=False).mean()

        delta = df["close"].diff()
        gain = delta.clip(lower=0).ewm(span=14, adjust=False).mean()
        loss = (-delta.clip(upper=0)).ewm(span=14, adjust=False).mean()
        df["rsi"] = 100 - (100 / (1 + gain / (loss + 1e-9)))

        return df

    def _calc_indicators_15m(self, df: pd.DataFrame, params: dict) -> pd.DataFrame:
        """Calculate EMA, ATR, ADX, MACD, EMA200 (for 15m candles)."""
        df = self._calc_indicators(df, params)

        # MACD (12, 26, 9)
        df["macd_line"] = (
            df["close"].ewm(span=12, adjust=False).mean()
            - df["close"].ewm(span=26, adjust=False).mean()
        )
        df["macd_signal"] = df["macd_line"].ewm(span=9, adjust=False).mean()

        # EMA200 for trend confirmation
        df["ema200"] = df["close"].ewm(span=200, adjust=False).mean()

        return df

    def _calc_indicators_adaptive(self, df: pd.DataFrame, params: dict) -> pd.DataFrame:
        """Calculate all indicators for 15m adaptive (trend + MR).
        Adds Bollinger Bands on top of standard 15m indicators."""
        df = self._calc_indicators_15m(df, params)

        # Bollinger Bands (20-period, 2.0 std)
        df["bb_mid"] = df["close"].rolling(window=20).mean()
        bb_std = df["close"].rolling(window=20).std()
        df["bb_upper"] = df["bb_mid"] + 2.0 * bb_std
        df["bb_lower"] = df["bb_mid"] - 2.0 * bb_std

        return df
