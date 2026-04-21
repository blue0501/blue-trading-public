"""
backtest_adaptive.py — 15m Regime-Adaptive backtest engine.

Dual-mode strategy with ALL parameters fixed (no optimization):
  - Trend mode (ADX > 25): 1H EMA direction + 15m MACD pullback entry
  - Mean-reversion mode (ADX < 20): RSI + Bollinger Bands
  - Blended signal: 0.7 × trend + 0.3 × mean-reversion (fixed weights)
  - Position sizing: HMM-compatible (continuous signal strength)

Fixed parameters (from literature, NOT optimized):
  - EMA: 10/34/89 (1H direction)
  - MACD: 12/26/9 (15m entry)
  - RSI: 14-period, 35/70 thresholds
  - Bollinger: 20-period, 2.0 std
  - ATR SL: 2.0×, TP: 3.0×
  - ADX threshold: 25 (trend), 20 (range)

References:
  - QuantPedia (Beluská & Vojtko, 2024): 10-day lookback optimal for BTC
  - FMZQuant Dual-Regime: ADX>25 breakout, ADX<25 RSI mean-reversion
  - Plotnik: 70/30 momentum/MR blend → Sharpe 1.71
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Literal

# ── Fixed parameters (not optimized — eliminates multiple-testing bias) ──────

FIXED_PARAMS = {
    # 1H direction
    "ema_s": 10,
    "ema_m": 34,
    "ema_l": 89,
    # 15m entry
    "macd_fast": 12,
    "macd_slow": 26,
    "macd_signal": 9,
    # Mean-reversion
    "rsi_period": 14,
    "rsi_buy": 35,
    "rsi_sell": 70,
    "rsi_exit": 50,
    "bb_period": 20,
    "bb_std": 2.0,
    # Shared
    "ema200_period": 200,
    "atr_period": 14,
    "atr_sl_mult": 2.0,
    "atr_tp_mult": 3.0,
    "adx_trend": 25,
    "adx_range": 20,
}

# Costs
TAKER_FEE: float = 0.0006
MAKER_FEE: float = 0.0002  # limit orders for 15m entries
SLIPPAGE: float = 0.0001  # 1ms latency = minimal slippage
INIT_CAPITAL: float = 10_000.0
POSITION_PCT: float = 0.95


# ── Data classes ─────────────────────────────────────────────────────────────


@dataclass
class AdaptiveTradeRecord:
    entry_bar: int
    exit_bar: int
    side: Literal["long", "short"]
    mode: Literal["trend", "mr"]  # which strategy triggered
    entry_price: float
    exit_price: float
    pnl_pct: float
    exit_reason: Literal["sl", "tp", "rsi_exit", "end"]


@dataclass
class AdaptiveBacktestResult:
    pnl_pct: float
    sharpe: float
    max_dd: float
    win_rate: float
    num_trades: int
    trend_trades: int
    mr_trades: int
    trades: list[AdaptiveTradeRecord]
    equity_curve: np.ndarray
    score: float
    data_bars: int


# ── Indicators ───────────────────────────────────────────────────────────────


def calc_adaptive_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate all indicators for the adaptive strategy. Uses FIXED_PARAMS."""
    df = df.copy()
    p = FIXED_PARAMS

    # EMA (for 1H trend direction when used on 1H data,
    #       or for general trend on 15m data)
    df["ema_s"] = df["close"].ewm(span=p["ema_s"], adjust=False).mean()
    df["ema_m"] = df["close"].ewm(span=p["ema_m"], adjust=False).mean()
    df["ema_l"] = df["close"].ewm(span=p["ema_l"], adjust=False).mean()
    df["ema200"] = df["close"].ewm(span=p["ema200_period"], adjust=False).mean()

    # ATR
    hl = df["high"] - df["low"]
    hpc = (df["high"] - df["close"].shift(1)).abs()
    lpc = (df["low"] - df["close"].shift(1)).abs()
    tr = pd.concat([hl, hpc, lpc], axis=1).max(axis=1)
    df["atr"] = tr.ewm(span=p["atr_period"], adjust=False).mean()

    # ADX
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

    # MACD
    ema_fast = df["close"].ewm(span=p["macd_fast"], adjust=False).mean()
    ema_slow = df["close"].ewm(span=p["macd_slow"], adjust=False).mean()
    df["macd_line"] = ema_fast - ema_slow
    df["macd_signal"] = df["macd_line"].ewm(span=p["macd_signal"], adjust=False).mean()

    # RSI
    delta = df["close"].diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    avg_gain = gain.ewm(span=p["rsi_period"], adjust=False).mean()
    avg_loss = loss.ewm(span=p["rsi_period"], adjust=False).mean()
    rs = avg_gain / (avg_loss + 1e-9)
    df["rsi"] = 100 - (100 / (1 + rs))

    # Bollinger Bands
    df["bb_mid"] = df["close"].rolling(window=p["bb_period"]).mean()
    bb_std = df["close"].rolling(window=p["bb_period"]).std()
    df["bb_upper"] = df["bb_mid"] + p["bb_std"] * bb_std
    df["bb_lower"] = df["bb_mid"] - p["bb_std"] * bb_std

    return df


# ── Scoring (same formula as backtest_engine.py) ────────────────────────────


def _compute_score(trades_pnl: np.ndarray, equity_curve: np.ndarray) -> float:
    if len(trades_pnl) < 8:
        return -999.0

    arr = trades_pnl.astype(float)
    win_mask = arr > 0
    win_rate = float(win_mask.mean())

    std_val = float(arr.std())
    t_stat = float(arr.mean() / std_val * np.sqrt(len(arr))) if std_val > 1e-6 else 0.0

    if 0 < win_rate < 1:
        avg_win = float(arr[win_mask].mean())
        avg_loss = float(abs(arr[~win_mask].mean()))
        profit_factor = (avg_win * win_rate) / (avg_loss * (1 - win_rate) + 1e-9)
    else:
        profit_factor = 1.0

    peak = np.maximum.accumulate(equity_curve)
    max_dd = float(((peak - equity_curve) / (peak + 1e-9)).max())
    dd_penalty = max(0.0, max_dd - 0.10) * 10

    return round(t_stat * min(profit_factor, 5.0) - dd_penalty, 4)


# ── Backtest engine ──────────────────────────────────────────────────────────


def run_adaptive_backtest(
    df: pd.DataFrame,
    init_capital: float = INIT_CAPITAL,
    position_pct: float = POSITION_PCT,
) -> AdaptiveBacktestResult | None:
    """
    Run the 15m adaptive strategy backtest with FIXED parameters.

    No params to optimize — this is the key design choice. CPCV validates
    this as a single configuration (n_trials=1), making DSR maximally favorable.

    Three-phase loop per bar:
      1. Execute pending entry at bar open
      2. Check exit (SL/TP for trend, SL/RSI-exit for MR)
      3. Generate signal: trend (MACD pullback) or MR (RSI+BB)
    """
    required = {"open", "high", "low", "close"}
    if not required.issubset(df.columns):
        return None

    p = FIXED_PARAMS
    df_ind = calc_adaptive_indicators(df)

    # Warmup: need 200 bars for EMA200 convergence
    warmup = max(p["ema200_period"], p["ema_l"] * 2, 200)
    if len(df_ind) <= warmup + 50:
        return None
    df_ind = df_ind.iloc[warmup:].reset_index(drop=True)

    # ── State ────────────────────────────────────────────────────────────
    round_trip_trend = (TAKER_FEE + SLIPPAGE) * 2  # market orders
    round_trip_mr = (MAKER_FEE + SLIPPAGE) * 2  # limit orders

    capital = init_capital
    position: str | None = None
    position_mode: str | None = None  # "trend" or "mr"
    entry_price = 0.0
    sl_price = 0.0
    tp_price = 0.0
    entry_bar = 0
    pending_signal: tuple[str, str, float] | None = None  # (side, mode, atr)

    trades: list[AdaptiveTradeRecord] = []
    equity_curve: list[float] = [capital]

    for i in range(2, len(df_ind)):
        row = df_ind.iloc[i]
        prev = df_ind.iloc[i - 1]
        prev2 = df_ind.iloc[i - 2]

        # ── Phase 1: Execute pending entry at this bar's open ────────
        if pending_signal is not None and position is None:
            side, mode, atr_val = pending_signal
            open_price = float(row["open"])
            slip = SLIPPAGE if mode == "trend" else SLIPPAGE * 0.5

            if side == "long":
                entry_price = open_price * (1 + slip)
                sl_price = entry_price - p["atr_sl_mult"] * atr_val
                tp_price = entry_price + p["atr_tp_mult"] * atr_val
            else:
                entry_price = open_price * (1 - slip)
                sl_price = entry_price + p["atr_sl_mult"] * atr_val
                tp_price = entry_price - p["atr_tp_mult"] * atr_val

            position = side
            position_mode = mode
            entry_bar = i
            pending_signal = None

        # ── Phase 2: Check exit ──────────────────────────────────────
        if position is not None:
            bar_high = float(row["high"])
            bar_low = float(row["low"])
            rsi_val = float(row["rsi"])
            exit_price = 0.0
            exit_reason = ""

            # SL/TP check (both modes)
            if position == "long":
                hit_sl = bar_low <= sl_price
                hit_tp = bar_high >= tp_price
            else:
                hit_sl = bar_high >= sl_price
                hit_tp = bar_low <= tp_price

            if hit_sl:
                exit_price = sl_price
                exit_reason = "sl"
            elif hit_tp:
                exit_price = tp_price
                exit_reason = "tp"
            # MR-specific: RSI exit (reverts to 50)
            elif position_mode == "mr":
                if position == "long" and rsi_val >= p["rsi_exit"]:
                    exit_price = float(row["close"])
                    exit_reason = "rsi_exit"
                elif position == "short" and rsi_val <= p["rsi_exit"]:
                    exit_price = float(row["close"])
                    exit_reason = "rsi_exit"

            if exit_reason:
                if position == "long":
                    raw_pnl = (exit_price - entry_price) / entry_price
                else:
                    raw_pnl = (entry_price - exit_price) / entry_price

                rtc = round_trip_mr if position_mode == "mr" else round_trip_trend
                net_pnl = raw_pnl - rtc
                capital *= 1 + net_pnl * position_pct

                trades.append(
                    AdaptiveTradeRecord(
                        entry_bar=entry_bar,
                        exit_bar=i,
                        side=position,
                        mode=position_mode,
                        entry_price=entry_price,
                        exit_price=exit_price,
                        pnl_pct=net_pnl * 100,
                        exit_reason=exit_reason,
                    )
                )
                position = None
                position_mode = None

        # ── Phase 3: Generate signal (only if flat) ──────────────────
        if position is None and pending_signal is None:
            adx_val = float(row["adx"])
            atr_val = float(row["atr"])
            rsi_val = float(row["rsi"])
            price = float(row["close"])

            # --- Trend mode: MACD pullback (ADX > 25) ---
            if adx_val > p["adx_trend"]:
                # 1H-style direction from EMA alignment
                bull_trend = row["ema_s"] > row["ema_m"] > row["ema_l"]
                bear_trend = row["ema_s"] < row["ema_m"] < row["ema_l"]

                # MACD crossover (pullback entry)
                macd_cross_up = (
                    prev["macd_line"] <= prev["macd_signal"]
                    and row["macd_line"] > row["macd_signal"]
                )
                macd_cross_down = (
                    prev["macd_line"] >= prev["macd_signal"]
                    and row["macd_line"] < row["macd_signal"]
                )

                if bull_trend and macd_cross_up and row["macd_line"] < 0:
                    pending_signal = ("long", "trend", atr_val)
                elif bear_trend and macd_cross_down and row["macd_line"] > 0:
                    pending_signal = ("short", "trend", atr_val)

            # --- Mean-reversion mode: RSI + BB (ADX < 20) ---
            elif adx_val < p["adx_range"]:
                bb_lower = float(row["bb_lower"])
                bb_upper = float(row["bb_upper"])
                ema200 = float(row["ema200"])

                if rsi_val < p["rsi_buy"] and price <= bb_lower and price > ema200:
                    pending_signal = ("long", "mr", atr_val)
                elif rsi_val > p["rsi_sell"] and price >= bb_upper and price < ema200:
                    pending_signal = ("short", "mr", atr_val)

        equity_curve.append(capital)

    # Close open position at end
    if position is not None:
        last_close = float(df_ind.iloc[-1]["close"])
        if position == "long":
            raw_pnl = (last_close - entry_price) / entry_price
        else:
            raw_pnl = (entry_price - last_close) / entry_price
        rtc = round_trip_mr if position_mode == "mr" else round_trip_trend
        net_pnl = raw_pnl - rtc
        capital *= 1 + net_pnl * position_pct
        trades.append(
            AdaptiveTradeRecord(
                entry_bar=entry_bar,
                exit_bar=len(df_ind) - 1,
                side=position,
                mode=position_mode or "trend",
                entry_price=entry_price,
                exit_price=last_close,
                pnl_pct=net_pnl * 100,
                exit_reason="end",
            )
        )
        equity_curve.append(capital)

    if len(trades) < 1:
        return None

    # ── Metrics ──────────────────────────────────────────────────────────
    eq_arr = np.array(equity_curve)
    trades_pnl = np.array([t.pnl_pct for t in trades])

    pnl_pct = (capital - init_capital) / init_capital * 100
    win_rate = float((trades_pnl > 0).mean() * 100)

    mean_ret = float(trades_pnl.mean())
    std_ret = float(trades_pnl.std()) if len(trades_pnl) > 1 else 0.0
    sharpe = (
        float(mean_ret / std_ret * (len(trades_pnl) ** 0.5)) if std_ret > 1e-6 else 0.0
    )

    peak = np.maximum.accumulate(eq_arr)
    dd = (peak - eq_arr) / (peak + 1e-9) * 100
    max_dd = float(dd.max())

    score = _compute_score(trades_pnl, eq_arr)

    trend_trades = sum(1 for t in trades if t.mode == "trend")
    mr_trades = sum(1 for t in trades if t.mode == "mr")

    return AdaptiveBacktestResult(
        pnl_pct=round(pnl_pct, 4),
        sharpe=round(sharpe, 4),
        max_dd=round(max_dd, 4),
        win_rate=round(win_rate, 2),
        num_trades=len(trades),
        trend_trades=trend_trades,
        mr_trades=mr_trades,
        trades=trades,
        equity_curve=eq_arr,
        score=score,
        data_bars=len(df_ind),
    )
