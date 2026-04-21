"""
backtest_engine.py — Unified backtest engine for EMA+ADX strategy.

Single source of truth for backtesting. Used by:
- coin_scanner.py  (coin selection)
- daily_optimize.py (parameter optimization)
- walk_forward.py  (out-of-sample validation)

Design principles:
- Signal logic matches strategy.py exactly (crossover detection, no DI filter)
- No look-ahead: signal on bar[i] → entry at bar[i+1] open
- Realistic fees + slippage
- Exit checks high/low wicks (not just close)
- Conservative: when SL and TP both hit on same bar, assume SL first
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Literal


# ── Constants ──────────────────────────────────────────────────────────────────
TAKER_FEE: float = 0.0006  # 0.06% per side (Bitget USDT-futures taker)
SLIPPAGE: float = 0.0002  # 0.02% per side
INIT_CAPITAL: float = 10_000.0
POSITION_PCT: float = 0.95
MIN_TRADES: int = 8

# Reduced search space (recommended): ema_l=89 fixed, adx_trend=20 fixed
# 6 EMA combos × 3 ATR_SL × 4 ATR_TP = 72 combinations (10x less overfitting)
SEARCH_SPACE: dict[str, list] = {
    "ema_s": [5, 8, 13],
    "ema_m": [21, 34],
    "ema_l": [89],
    "atr_sl": [1.5, 2.0, 2.5],
    "atr_tp": [2.5, 3.0, 3.5, 4.0],
    "adx_trend": [20],
}

# Full legacy search space (for comparison / backward compatibility)
FULL_SEARCH_SPACE: dict[str, list] = {
    "ema_s": [5, 8, 13],
    "ema_m": [21, 34],
    "ema_l": [55, 89],
    "atr_sl": [1.5, 2.0, 2.5],
    "atr_tp": [2.5, 3.0, 3.5, 4.0],
    "adx_trend": [20, 25, 30],
}


# ── Data classes ───────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class BacktestParams:
    """Strategy parameters — immutable after creation."""

    ema_s: int
    ema_m: int
    ema_l: int
    atr_sl_mult: float
    atr_tp_mult: float
    adx_trend: float

    def to_dict(self) -> dict:
        return {
            "ema_s": self.ema_s,
            "ema_m": self.ema_m,
            "ema_l": self.ema_l,
            "atr_sl_mult": self.atr_sl_mult,
            "atr_tp_mult": self.atr_tp_mult,
            "adx_trend": self.adx_trend,
            "adx_range": 15.0,  # kept for live strategy.py compatibility
        }


@dataclass
class TradeRecord:
    """Single trade result."""

    entry_bar: int
    exit_bar: int
    side: Literal["long", "short"]
    entry_price: float
    exit_price: float
    pnl_pct: float  # net of fees, in %
    exit_reason: Literal["sl", "tp", "end"]


@dataclass
class BacktestResult:
    """Complete backtest output."""

    pnl_pct: float
    sharpe: float
    max_dd: float
    win_rate: float
    num_trades: int
    trades: list[TradeRecord]
    equity_curve: np.ndarray
    score: float
    data_bars: int


# ── Indicators (matches strategy.py._calc_indicators exactly) ──────────────


def calc_indicators(df: pd.DataFrame, params: BacktestParams) -> pd.DataFrame:
    """Calculate EMA, ATR, ADX. Returns a new DataFrame (no mutation of input)."""
    df = df.copy()

    # EMA
    df["ema_s"] = df["close"].ewm(span=params.ema_s, adjust=False).mean()
    df["ema_m"] = df["close"].ewm(span=params.ema_m, adjust=False).mean()
    df["ema_l"] = df["close"].ewm(span=params.ema_l, adjust=False).mean()

    # ATR (14-period)
    hl = df["high"] - df["low"]
    hpc = (df["high"] - df["close"].shift(1)).abs()
    lpc = (df["low"] - df["close"].shift(1)).abs()
    tr = pd.concat([hl, hpc, lpc], axis=1).max(axis=1)
    df["atr"] = tr.ewm(span=14, adjust=False).mean()

    # ADX — matches strategy.py lines 228-241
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

    return df


# ── Scoring ────────────────────────────────────────────────────────────────────


def compute_score(
    trades_pnl: np.ndarray,
    equity_curve: np.ndarray,
    min_trades: int = MIN_TRADES,
) -> float:
    """
    Unified scoring: t-statistic × profit_factor − drawdown_penalty.

    - t-stat naturally penalizes low trade counts (sqrt(N) scaling)
    - profit_factor captures win_rate and payoff ratio together
    - dd_penalty is non-linear: kicks in above 10% drawdown only
    """
    if len(trades_pnl) < min_trades:
        return -999.0

    arr = trades_pnl.astype(float)
    win_mask = arr > 0
    win_rate = float(win_mask.mean())

    # t-statistic of trade returns
    std_val = float(arr.std())
    if std_val < 1e-6:
        t_stat = 0.0
    else:
        t_stat = float(arr.mean() / std_val * np.sqrt(len(arr)))

    if 0 < win_rate < 1:
        avg_win = float(arr[win_mask].mean())
        avg_loss = float(abs(arr[~win_mask].mean()))
        profit_factor = (avg_win * win_rate) / (avg_loss * (1 - win_rate) + 1e-9)
    else:
        profit_factor = 1.0

    # Max drawdown from equity curve (as ratio, e.g. 0.05 = 5%)
    peak = np.maximum.accumulate(equity_curve)
    max_dd = float(((peak - equity_curve) / (peak + 1e-9)).max())

    # Penalty only above 10% drawdown
    dd_penalty = max(0.0, max_dd - 0.10) * 10

    score = t_stat * min(profit_factor, 5.0) - dd_penalty
    return round(score, 4)


# ── Backtest engine ────────────────────────────────────────────────────────────


def run_backtest(
    df: pd.DataFrame,
    params: BacktestParams,
    init_capital: float = INIT_CAPITAL,
    position_pct: float = POSITION_PCT,
    taker_fee: float = TAKER_FEE,
    slippage: float = SLIPPAGE,
) -> BacktestResult | None:
    """
    Run a single backtest pass. Returns None if insufficient data/trades.

    Three-phase loop per bar:
      1. Execute pending entry at this bar's OPEN  (no look-ahead)
      2. Check exit via SL/TP on high/low wicks
      3. Generate signal for NEXT bar's entry  (crossover, no DI filter)
    """
    required = {"open", "high", "low", "close"}
    if not required.issubset(df.columns):
        return None

    df_ind = calc_indicators(df, params)

    # Warmup: drop first max(ema_l*2, 100) bars for indicator convergence
    warmup = max(params.ema_l * 2, 100)
    if len(df_ind) <= warmup + 20:
        return None
    df_ind = df_ind.iloc[warmup:].reset_index(drop=True)

    # ── State ──────────────────────────────────────────────────────────────
    round_trip_cost = (taker_fee + slippage) * 2
    capital = init_capital
    position: str | None = None  # "long" | "short" | None
    entry_price = 0.0
    sl_price = 0.0
    tp_price = 0.0
    entry_bar = 0
    pending_signal: tuple[str, float] | None = None  # (side, atr_val)

    trades: list[TradeRecord] = []
    equity_curve: list[float] = [capital]

    for i in range(1, len(df_ind)):
        row = df_ind.iloc[i]
        prev = df_ind.iloc[i - 1]

        # ── Phase 1: Execute pending entry at this bar's open ──────────
        if pending_signal is not None and position is None:
            side, atr_val = pending_signal
            open_price = float(row["open"])
            if side == "long":
                entry_price = open_price * (1 + slippage)
                sl_price = entry_price - params.atr_sl_mult * atr_val
                tp_price = entry_price + params.atr_tp_mult * atr_val
            else:
                entry_price = open_price * (1 - slippage)
                sl_price = entry_price + params.atr_sl_mult * atr_val
                tp_price = entry_price - params.atr_tp_mult * atr_val
            position = side
            entry_bar = i
            pending_signal = None

        # ── Phase 2: Check exit on current bar (high/low wicks) ────────
        if position is not None:
            bar_high = float(row["high"])
            bar_low = float(row["low"])

            if position == "long":
                hit_sl = bar_low <= sl_price
                hit_tp = bar_high >= tp_price
            else:
                hit_sl = bar_high >= sl_price
                hit_tp = bar_low <= tp_price

            if hit_sl or hit_tp:
                # Conservative: SL takes priority when both hit on same bar
                if hit_sl:
                    exit_price = sl_price
                    exit_reason: Literal["sl", "tp"] = "sl"
                else:
                    exit_price = tp_price
                    exit_reason = "tp"

                if position == "long":
                    raw_pnl = (exit_price - entry_price) / entry_price
                else:
                    raw_pnl = (entry_price - exit_price) / entry_price

                net_pnl = raw_pnl - round_trip_cost
                capital *= 1 + net_pnl * position_pct

                trades.append(
                    TradeRecord(
                        entry_bar=entry_bar,
                        exit_bar=i,
                        side=position,
                        entry_price=entry_price,
                        exit_price=exit_price,
                        pnl_pct=net_pnl * 100,
                        exit_reason=exit_reason,
                    )
                )
                position = None

        # ── Phase 3: Generate signal for NEXT bar (only if flat) ───────
        if position is None and pending_signal is None:
            adx_val = float(row["adx"])
            if adx_val > params.adx_trend:
                # Crossover detection — matches strategy.py lines 273-276
                bull_now = row["ema_s"] > row["ema_m"] > row["ema_l"]
                bull_prev = prev["ema_s"] > prev["ema_m"] > prev["ema_l"]
                bear_now = row["ema_s"] < row["ema_m"] < row["ema_l"]
                bear_prev = prev["ema_s"] < prev["ema_m"] < prev["ema_l"]

                if bull_now and not bull_prev:
                    pending_signal = ("long", float(row["atr"]))
                elif bear_now and not bear_prev:
                    pending_signal = ("short", float(row["atr"]))

        equity_curve.append(capital)

    # Close open position at end (mark-to-market)
    if position is not None:
        last_close = float(df_ind.iloc[-1]["close"])
        if position == "long":
            raw_pnl = (last_close - entry_price) / entry_price
        else:
            raw_pnl = (entry_price - last_close) / entry_price
        net_pnl = raw_pnl - round_trip_cost
        capital *= 1 + net_pnl * position_pct
        trades.append(
            TradeRecord(
                entry_bar=entry_bar,
                exit_bar=len(df_ind) - 1,
                side=position,
                entry_price=entry_price,
                exit_price=last_close,
                pnl_pct=net_pnl * 100,
                exit_reason="end",
            )
        )
        equity_curve.append(capital)

    if len(trades) < 1:
        return None

    # ── Compute metrics ────────────────────────────────────────────────────
    eq_arr = np.array(equity_curve)
    trades_pnl = np.array([t.pnl_pct for t in trades])

    pnl_pct = (capital - init_capital) / init_capital * 100
    win_rate = float((trades_pnl > 0).mean() * 100)

    # Per-trade t-statistic (used as Sharpe proxy)
    mean_ret = float(trades_pnl.mean())
    std_ret = float(trades_pnl.std()) if len(trades_pnl) > 1 else 0.0
    if std_ret < 1e-6:
        sharpe = 0.0  # insufficient data to compute meaningful Sharpe
    else:
        sharpe = float(mean_ret / std_ret * (len(trades_pnl) ** 0.5))

    # Max drawdown (%)
    peak = np.maximum.accumulate(eq_arr)
    dd = (peak - eq_arr) / (peak + 1e-9) * 100
    max_dd = float(dd.max())

    # Unified score (trades_pnl in %, equity in absolute — score handles both)
    score = compute_score(trades_pnl, eq_arr)

    return BacktestResult(
        pnl_pct=round(pnl_pct, 4),
        sharpe=round(sharpe, 4),
        max_dd=round(max_dd, 4),
        win_rate=round(win_rate, 2),
        num_trades=len(trades),
        trades=trades,
        equity_curve=eq_arr,
        score=score,
        data_bars=len(df_ind),
    )
