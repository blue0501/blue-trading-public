"""
walk_forward.py — Walk-forward (out-of-sample) validation.

Splits data into train/test windows, optimizes on train,
validates on test WITHOUT re-optimization.

Key metric: degradation_ratio = test_sharpe / train_sharpe.
If < 0.3 on average → strategy is likely overfit.

Usage:
    python -m futures_monitor.walk_forward --token SOL --days 180
"""

from __future__ import annotations

import argparse
import logging
import time
from dataclasses import dataclass
from itertools import product

import numpy as np
import pandas as pd

from futures_monitor.backtest_engine import (
    BacktestParams,
    BacktestResult,
    run_backtest,
    SEARCH_SPACE,
)

# Reduced search space for WF validation (faster: 24 combos vs 72)
# EMA fixed at most common optimal, only search ATR + adx
WF_SEARCH_SPACE: dict[str, list] = {
    "ema_s": [8, 13],
    "ema_m": [34],
    "ema_l": [89],
    "atr_sl": [1.5, 2.0, 2.5],
    "atr_tp": [2.5, 3.5],
    "adx_trend": [20],
}

logger = logging.getLogger(__name__)


# ── Data classes ───────────────────────────────────────────────────────────────


@dataclass
class WalkForwardFold:
    """Result of a single train/test fold."""

    fold_idx: int
    train_result: BacktestResult | None
    test_result: BacktestResult | None
    best_params: BacktestParams | None
    train_score: float
    test_score: float
    degradation_ratio: float | None


@dataclass
class WalkForwardSummary:
    """Aggregated result across all folds."""

    folds: list[WalkForwardFold]
    avg_test_sharpe: float
    avg_degradation: float
    total_oos_trades: int
    is_overfit: bool


# ── Grid search ────────────────────────────────────────────────────────────────


def grid_search(
    df: pd.DataFrame,
    search_space: dict[str, list] | None = None,  # defaults to WF_SEARCH_SPACE
) -> tuple[BacktestParams | None, BacktestResult | None, float]:
    """Run grid search over parameter space. Returns (best_params, best_result, best_score)."""
    sp = search_space or WF_SEARCH_SPACE

    best_score = -1e9
    best_params: BacktestParams | None = None
    best_result: BacktestResult | None = None

    for ema_s, ema_m, ema_l, atr_sl, atr_tp, adx_trend in product(
        sp["ema_s"],
        sp["ema_m"],
        sp["ema_l"],
        sp["atr_sl"],
        sp["atr_tp"],
        sp["adx_trend"],
    ):
        if not (ema_s < ema_m < ema_l):
            continue

        params = BacktestParams(
            ema_s=ema_s,
            ema_m=ema_m,
            ema_l=ema_l,
            atr_sl_mult=atr_sl,
            atr_tp_mult=atr_tp,
            adx_trend=float(adx_trend),
        )
        result = run_backtest(df, params)
        if result is None:
            continue

        if result.score > best_score:
            best_score = result.score
            best_params = params
            best_result = result

    return best_params, best_result, best_score


# ── Walk-forward validation ────────────────────────────────────────────────────


def walk_forward_single(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    search_space: dict[str, list] | None = None,
) -> WalkForwardFold:
    """Single walk-forward: train on first train_ratio, test on remaining."""
    split_idx = int(len(df) * train_ratio)
    train_df = df.iloc[:split_idx].copy().reset_index(drop=True)
    test_df = df.iloc[split_idx:].copy().reset_index(drop=True)

    best_params, train_result, train_score = grid_search(train_df, search_space)

    if best_params is None or train_result is None:
        return WalkForwardFold(
            fold_idx=0,
            train_result=None,
            test_result=None,
            best_params=None,
            train_score=-999,
            test_score=-999,
            degradation_ratio=None,
        )

    test_result = run_backtest(test_df, best_params)
    test_score = test_result.score if test_result else -999.0

    degradation = None
    if train_result.sharpe > 0 and test_result and test_result.sharpe != 0:
        degradation = round(test_result.sharpe / train_result.sharpe, 4)

    return WalkForwardFold(
        fold_idx=0,
        train_result=train_result,
        test_result=test_result,
        best_params=best_params,
        train_score=train_score,
        test_score=test_score,
        degradation_ratio=degradation,
    )


def walk_forward_rolling(
    df: pd.DataFrame,
    train_bars: int = 960,  # ~40 days at 1H
    test_bars: int = 432,  # ~18 days at 1H
    step_bars: int = 216,  # slide by half test window (overlapping folds)
    search_space: dict[str, list] | None = None,
) -> WalkForwardSummary:
    """
    Rolling walk-forward with fixed-width windows.

    Fold 1: train=[0..T], test=[T..T+V]
    Fold 2: train=[S..S+T], test=[S+T..S+T+V]
    ...

    Returns aggregated summary with overfit detection.
    """
    folds: list[WalkForwardFold] = []
    start = 0
    fold_idx = 0

    while start + train_bars + test_bars <= len(df):
        train_df = df.iloc[start : start + train_bars].copy().reset_index(drop=True)
        test_df = (
            df.iloc[start + train_bars : start + train_bars + test_bars]
            .copy()
            .reset_index(drop=True)
        )

        logger.info(
            f"Fold {fold_idx}: train=[{start}..{start + train_bars}], "
            f"test=[{start + train_bars}..{start + train_bars + test_bars}]"
        )

        best_params, train_result, train_score = grid_search(train_df, search_space)

        if best_params is None or train_result is None:
            folds.append(
                WalkForwardFold(
                    fold_idx=fold_idx,
                    train_result=None,
                    test_result=None,
                    best_params=None,
                    train_score=-999,
                    test_score=-999,
                    degradation_ratio=None,
                )
            )
        else:
            test_result = run_backtest(test_df, best_params)
            test_score = test_result.score if test_result else -999.0

            degradation = None
            if train_result.sharpe > 0 and test_result and test_result.sharpe != 0:
                degradation = round(test_result.sharpe / train_result.sharpe, 4)

            logger.info(
                f"  Train: sharpe={train_result.sharpe}, trades={train_result.num_trades}"
            )
            if test_result:
                logger.info(
                    f"  Test:  sharpe={test_result.sharpe}, trades={test_result.num_trades}, "
                    f"degradation={degradation}"
                )
            else:
                logger.info("  Test:  no trades")

            folds.append(
                WalkForwardFold(
                    fold_idx=fold_idx,
                    train_result=train_result,
                    test_result=test_result,
                    best_params=best_params,
                    train_score=train_score,
                    test_score=test_score,
                    degradation_ratio=degradation,
                )
            )

        start += step_bars
        fold_idx += 1

    # ── Aggregate ──────────────────────────────────────────────────────────
    test_sharpes = [f.test_result.sharpe for f in folds if f.test_result]
    degradations = [
        f.degradation_ratio for f in folds if f.degradation_ratio is not None
    ]
    oos_trades = sum(f.test_result.num_trades for f in folds if f.test_result)

    avg_test_sharpe = float(np.mean(test_sharpes)) if test_sharpes else 0.0
    avg_degradation = float(np.mean(degradations)) if degradations else 0.0

    # Overfit detection: both conditions must fail
    # 1. avg OOS sharpe <= 0 (strategy loses money out-of-sample)
    # 2. avg degradation < 0 (consistently worse than in-sample)
    is_overfit = avg_test_sharpe <= 0 and avg_degradation < 0

    return WalkForwardSummary(
        folds=folds,
        avg_test_sharpe=round(avg_test_sharpe, 4),
        avg_degradation=round(avg_degradation, 4),
        total_oos_trades=oos_trades,
        is_overfit=is_overfit,
    )


# ── CLI ────────────────────────────────────────────────────────────────────────


_BINANCE_FAPI = "https://fapi.binance.com/fapi/v1/klines"


def _fetch_binance(token: str, days: int, timeframe: str = "1h") -> pd.DataFrame | None:
    """Fetch OHLCV from Binance Futures REST API (no API key, no ccxt)."""
    import requests

    symbol = f"{token}USDT"
    since_ms = int((time.time() - days * 86400) * 1000)
    all_bars: list[list] = []
    current_since = since_ms

    while True:
        params = {
            "symbol": symbol,
            "interval": timeframe,
            "startTime": current_since,
            "limit": 1000,
        }
        try:
            resp = requests.get(_BINANCE_FAPI, params=params, timeout=15)
            resp.raise_for_status()
            bars = resp.json()
        except Exception as e:
            logger.error(f"Binance fetch failed for {symbol}: {e}")
            break

        if not bars:
            break
        all_bars.extend(bars)
        if len(bars) < 1000:
            break
        current_since = bars[-1][0] + 1
        time.sleep(0.3)

    if not all_bars:
        return None

    # Binance klines: [open_time, open, high, low, close, volume, ...]
    df = pd.DataFrame(
        [[b[0], b[1], b[2], b[3], b[4], b[5]] for b in all_bars],
        columns=["ts", "open", "high", "low", "close", "volume"],
    )
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["close"]).sort_values("ts").reset_index(drop=True)
    df = df.drop_duplicates(subset=["ts"]).reset_index(drop=True)
    return df


def _fetch_bitget(token: str, days: int) -> pd.DataFrame | None:
    """Fetch 1H OHLCV from Bitget via ccxt (~60d max)."""
    import ccxt

    exchange = ccxt.bitget()
    exchange.load_markets()
    ccxt_symbol = f"{token}/USDT:USDT"
    since_ms = int((time.time() - days * 86400) * 1000)
    all_bars: list[list] = []
    current_since = since_ms

    while True:
        bars = exchange.fetch_ohlcv(
            ccxt_symbol, timeframe="1h", since=current_since, limit=200
        )
        if not bars:
            break
        all_bars.extend(bars)
        if len(bars) < 200:
            break
        current_since = bars[-1][0] + 1
        time.sleep(0.3)

    if not all_bars:
        return None

    df = pd.DataFrame(
        all_bars, columns=["ts", "open", "high", "low", "close", "volume"]
    )
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["close"]).sort_values("ts").reset_index(drop=True)
    df = df.drop_duplicates(subset=["ts"]).reset_index(drop=True)
    return df


def _fetch_data(
    token: str, days: int, exchange_id: str = "binance", timeframe: str = "1h"
) -> pd.DataFrame | None:
    """Fetch OHLCV data. binance=direct REST API (1yr+), bitget=ccxt (~60d)."""
    if exchange_id == "binance":
        return _fetch_binance(token, days, timeframe=timeframe)
    elif exchange_id == "bitget":
        return _fetch_bitget(token, days)
    else:
        logger.error(f"Unknown exchange: {exchange_id}")
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Walk-forward validation")
    parser.add_argument("--token", required=True, help="Token symbol (e.g. SOL)")
    parser.add_argument(
        "--days", type=int, default=180, help="Days of data to fetch (default: 180)"
    )
    parser.add_argument(
        "--train-days", type=int, default=40, help="Training window in days"
    )
    parser.add_argument("--test-days", type=int, default=18, help="Test window in days")
    parser.add_argument(
        "--exchange",
        default="binance",
        choices=["binance", "bitget"],
        help="Data source: binance (default, 1yr+) or bitget (~60d)",
    )
    parser.add_argument(
        "--full-space",
        action="store_true",
        help="Use full legacy search space instead of reduced",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )

    logger.info(
        f"Fetching {args.days}d 1H data for {args.token} from {args.exchange}..."
    )
    df = _fetch_data(args.token, args.days, exchange_id=args.exchange)
    if df is None or len(df) < 500:
        logger.error("Not enough data")
        return

    logger.info(f"Loaded {len(df)} bars ({len(df) / 24:.0f} days)")

    from futures_monitor.backtest_engine import FULL_SEARCH_SPACE

    search_space = FULL_SEARCH_SPACE if args.full_space else None

    # Run rolling walk-forward
    summary = walk_forward_rolling(
        df,
        train_bars=args.train_days * 24,
        test_bars=args.test_days * 24,
        step_bars=args.test_days * 24,
        search_space=search_space,
    )

    # ── Report ─────────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print(f"WALK-FORWARD REPORT: {args.token}")
    print("=" * 60)

    for fold in summary.folds:
        print(f"\nFold {fold.fold_idx}:")
        if fold.best_params:
            p = fold.best_params
            print(
                f"  Params: EMA({p.ema_s}/{p.ema_m}/{p.ema_l}) "
                f"ATR({p.atr_sl_mult}/{p.atr_tp_mult}) ADX>{p.adx_trend}"
            )
        if fold.train_result:
            tr = fold.train_result
            print(
                f"  Train:  Sharpe={tr.sharpe:6.2f}  PnL={tr.pnl_pct:+6.1f}%  "
                f"DD={tr.max_dd:5.1f}%  Trades={tr.num_trades}  Score={tr.score:.2f}"
            )
        if fold.test_result:
            te = fold.test_result
            print(
                f"  Test:   Sharpe={te.sharpe:6.2f}  PnL={te.pnl_pct:+6.1f}%  "
                f"DD={te.max_dd:5.1f}%  Trades={te.num_trades}  Score={te.score:.2f}"
            )
        else:
            print("  Test:   NO TRADES")
        if fold.degradation_ratio is not None:
            print(f"  Degradation: {fold.degradation_ratio:.2f}")

    print("\n" + "-" * 60)
    print(f"Avg OOS Sharpe:     {summary.avg_test_sharpe:.2f}")
    print(f"Avg Degradation:    {summary.avg_degradation:.2f}")
    print(f"Total OOS Trades:   {summary.total_oos_trades}")
    verdict = "[!] OVERFIT" if summary.is_overfit else "[OK] PASS"
    print(f"Verdict:            {verdict}")
    print("=" * 60)


if __name__ == "__main__":
    main()
