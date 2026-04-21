"""
cpcv_validation.py — Combinatorial Purged Cross-Validation (CPCV) + Deflated Sharpe Ratio

Replaces walk-forward rolling validation with academically superior methods:
  1. CPCV: generates C(N,k) train/test combinations from N groups, producing
     multiple independent backtest paths instead of a single sequential path.
  2. Purging + Embargo: prevents information leakage between train/test sets.
  3. Deflated Sharpe Ratio (DSR): corrects observed Sharpe for multiple-testing
     bias (Bailey & López de Prado, 2014).
  4. PBO (Probability of Backtest Overfitting): measures likelihood that the
     best in-sample config underperforms out-of-sample (Bailey et al., 2015).

References:
  - Bailey et al., "The Probability of Backtest Overfitting" (2015)
  - Bailey & López de Prado, "The Deflated Sharpe Ratio" (2014)
  - Arian et al., "Backtest Overfitting in the ML Era" (2024, ScienceDirect)
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field
from itertools import combinations

import numpy as np
import pandas as pd

from futures_monitor.backtest_engine import BacktestParams, BacktestResult, run_backtest

logger = logging.getLogger(__name__)


# ── Data Structures ───────────────────────────────────────────────────────────


@dataclass
class CPCVFold:
    """Result of a single CPCV train/test combination."""

    fold_idx: int
    train_sharpe: float
    test_sharpe: float
    test_trades: int
    best_params: BacktestParams | None
    test_pnl_pct: float = 0.0


@dataclass
class CPCVSummary:
    """Aggregated result of CPCV validation."""

    folds: list[CPCVFold] = field(default_factory=list)
    n_groups: int = 0
    n_test_groups: int = 0
    n_combinations: int = 0

    # Aggregated metrics
    avg_oos_sharpe: float = 0.0
    median_oos_sharpe: float = 0.0
    oos_sharpe_std: float = 0.0
    pct_10_oos_sharpe: float = 0.0  # 10th percentile (worst-case)
    total_oos_trades: int = 0

    # Deflated Sharpe Ratio
    dsr: float = 0.0  # 0-1, >0.95 = strong signal

    # Probability of Backtest Overfitting
    pbo: float = 1.0  # 0-1, <0.25 = likely real edge

    # Verdict
    is_robust: bool = False


# ── CPCV Split Generator ─────────────────────────────────────────────────────


def _generate_cpcv_splits(
    n_bars: int,
    n_groups: int = 6,
    n_test_groups: int = 2,
    purge_bars: int = 24,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Generate CPCV train/test splits with purging.

    Divides data into `n_groups` contiguous blocks, then generates all
    C(n_groups, n_test_groups) combinations. For each combination, test blocks
    are the selected groups; train blocks are the remaining groups with
    `purge_bars` removed at train/test boundaries.

    Parameters
    ----------
    n_bars : int
        Total number of bars in the dataset.
    n_groups : int
        Number of contiguous groups to split data into (S in literature).
        Must be even for PBO calculation. Default 6.
    n_test_groups : int
        Number of groups used as test set per combination. Default 2.
    purge_bars : int
        Bars to remove at train/test boundaries to prevent leakage.

    Returns
    -------
    list of (train_indices, test_indices) tuples
    """
    # Assign each bar to a group
    group_size = n_bars // n_groups
    group_labels = np.arange(n_bars) // group_size
    group_labels = np.clip(group_labels, 0, n_groups - 1)

    # Group start/end indices
    group_ranges = {}
    for g in range(n_groups):
        indices = np.where(group_labels == g)[0]
        group_ranges[g] = (indices[0], indices[-1])

    # Generate all C(n_groups, n_test_groups) combinations
    all_combos = list(combinations(range(n_groups), n_test_groups))
    splits = []

    for test_groups in all_combos:
        test_set = set(test_groups)
        train_groups = [g for g in range(n_groups) if g not in test_set]

        # Collect test indices
        test_indices = []
        for g in test_groups:
            start, end = group_ranges[g]
            test_indices.extend(range(start, end + 1))

        # Collect train indices with purging at boundaries
        train_indices = []
        for g in train_groups:
            start, end = group_ranges[g]
            # Purge bars adjacent to any test group
            purge_start = start
            purge_end = end
            for tg in test_groups:
                t_start, t_end = group_ranges[tg]
                # If this train group is right before a test group
                if end < t_start and t_start - end <= purge_bars + 1:
                    purge_end = min(end, t_start - purge_bars - 1)
                # If this train group is right after a test group
                if start > t_end and start - t_end <= purge_bars + 1:
                    purge_start = max(start, t_end + purge_bars + 1)

            if purge_start <= purge_end:
                train_indices.extend(range(purge_start, purge_end + 1))

        if len(train_indices) > 100 and len(test_indices) > 50:
            splits.append(
                (np.array(train_indices, dtype=int), np.array(test_indices, dtype=int))
            )

    return splits


# ── Grid Search (same interface as walk_forward.py) ───────────────────────────


def _grid_search(
    df: pd.DataFrame,
    search_space: dict[str, list],
) -> tuple[BacktestParams | None, BacktestResult | None, float]:
    """Run grid search on a DataFrame, return best params + result + score."""
    from itertools import product as iter_product

    sp = search_space
    best_score = -1e9
    best_params: BacktestParams | None = None
    best_result: BacktestResult | None = None

    for ema_s, ema_m, ema_l, atr_sl, atr_tp, adx_trend in iter_product(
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


# ── Deflated Sharpe Ratio ─────────────────────────────────────────────────────


def _estimated_sharpe_ratio_stdev(
    n: int, skewness: float, kurtosis: float, sr: float
) -> float:
    """
    Standard deviation of the Sharpe ratio estimator.

    Generalizes for non-normal returns (Bailey & López de Prado, 2012).
    kurtosis here is the raw kurtosis (not excess), i.e. normal = 3.
    """
    if n <= 1:
        return 1.0
    val = (1 + 0.5 * sr**2 - skewness * sr + ((kurtosis - 3) / 4) * sr**2) / (n - 1)
    return math.sqrt(max(val, 1e-10))


def _expected_maximum_sr(
    n_independent_trials: int,
    sr_std: float,
    expected_mean_sr: float = 0.0,
) -> float:
    """
    Expected maximum Sharpe ratio from n independent trials.

    Uses the extreme value theorem approximation (Bailey & López de Prado, 2014).
    """
    from scipy.stats import norm

    if n_independent_trials <= 1:
        return expected_mean_sr

    emc = 0.5772156649  # Euler-Mascheroni constant
    z = norm.ppf(1 - 1.0 / n_independent_trials)

    max_z = (1 - emc) * z + emc * norm.ppf(1 - 1.0 / (n_independent_trials * math.e))
    return expected_mean_sr + sr_std * max_z


def compute_deflated_sharpe_ratio(
    observed_sr: float,
    n_trials: int,
    n_obs: int,
    skewness: float = 0.0,
    kurtosis: float = 3.0,
    sr_std: float | None = None,
) -> float:
    """
    Compute the Deflated Sharpe Ratio (DSR).

    DSR = PSR(SR_observed, SR_benchmark=E[max SR])

    Parameters
    ----------
    observed_sr : float
        The observed (best) Sharpe ratio.
    n_trials : int
        Number of parameter configurations tested (search space size).
    n_obs : int
        Number of return observations (trades or bars).
    skewness : float
        Skewness of the return distribution.
    kurtosis : float
        Raw kurtosis (normal = 3).
    sr_std : float, optional
        Std dev of SR estimator. If None, computed from moments.

    Returns
    -------
    float
        DSR value in [0, 1]. >0.95 = strong evidence of real edge.
    """
    from scipy.stats import norm

    if sr_std is None:
        sr_std = _estimated_sharpe_ratio_stdev(n_obs, skewness, kurtosis, observed_sr)

    # Expected max SR from luck alone (the benchmark)
    sr_benchmark = _expected_maximum_sr(n_trials, sr_std)

    # Probabilistic Sharpe Ratio: P(true SR > benchmark)
    if sr_std < 1e-10:
        return 1.0 if observed_sr > sr_benchmark else 0.0

    z = (observed_sr - sr_benchmark) / sr_std
    return float(norm.cdf(z))


# ── PBO (Probability of Backtest Overfitting) ─────────────────────────────────


def compute_pbo(
    is_sharpes: list[list[float]],
    oos_sharpes: list[list[float]],
) -> float:
    """
    Compute Probability of Backtest Overfitting (PBO).

    For each CSCV combination:
      1. Find which config has the best in-sample Sharpe
      2. Get that config's out-of-sample rank (as logit)
      3. PBO = fraction of combinations where best-IS config ranks below median OOS

    Parameters
    ----------
    is_sharpes : list of lists
        Shape [n_combinations][n_configs]. In-sample Sharpe for each config.
    oos_sharpes : list of lists
        Shape [n_combinations][n_configs]. Out-of-sample Sharpe for each config.

    Returns
    -------
    float
        PBO in [0, 1]. <0.25 = likely real edge. >0.50 = probably overfit.
    """
    n_combos = len(is_sharpes)
    if n_combos == 0:
        return 1.0

    n_configs = len(is_sharpes[0])
    if n_configs <= 1:
        return 0.0

    logits = []
    for c in range(n_combos):
        is_sr = np.array(is_sharpes[c])
        oos_sr = np.array(oos_sharpes[c])

        # Best in-sample config
        best_is_idx = int(np.argmax(is_sr))

        # Rank of that config out-of-sample (0 = worst, n_configs-1 = best)
        oos_ranks = np.argsort(np.argsort(oos_sr))  # rank array
        best_is_oos_rank = oos_ranks[best_is_idx]

        # Relative rank (0 to 1)
        omega = (best_is_oos_rank + 0.5) / n_configs

        # Logit transform
        omega = np.clip(omega, 0.01, 0.99)
        logit = math.log(omega / (1 - omega))
        logits.append(logit)

    # PBO = fraction of logits < 0 (best IS config ranks below median OOS)
    logits = np.array(logits)
    pbo = float(np.mean(logits < 0))
    return pbo


# ── Main CPCV Validation Entry Point ─────────────────────────────────────────


def cpcv_validate(
    df: pd.DataFrame,
    search_space: dict[str, list],
    n_groups: int = 6,
    n_test_groups: int = 2,
    purge_bars: int = 24,
) -> CPCVSummary:
    """
    Run Combinatorial Purged Cross-Validation on a dataset.

    1. Split data into n_groups contiguous blocks
    2. Generate C(n_groups, n_test_groups) train/test combinations
    3. For each combination: grid-search on train, evaluate on test
    4. Compute aggregated OOS Sharpe, DSR, and PBO

    Parameters
    ----------
    df : pd.DataFrame
        OHLCV data with columns [ts, open, high, low, close, volume].
    search_space : dict
        Parameter grid (same format as walk_forward.py).
    n_groups : int
        Number of data groups (default 6 → C(6,2)=15 combinations).
    n_test_groups : int
        Groups per test set (default 2).
    purge_bars : int
        Bars to purge at train/test boundaries (default 24 = 1 day at 1H).

    Returns
    -------
    CPCVSummary
        Contains folds, aggregated metrics, DSR, PBO, and verdict.
    """
    t_start = time.perf_counter()

    summary = CPCVSummary(
        n_groups=n_groups,
        n_test_groups=n_test_groups,
    )

    # Step 1: Generate CPCV splits
    splits = _generate_cpcv_splits(
        n_bars=len(df),
        n_groups=n_groups,
        n_test_groups=n_test_groups,
        purge_bars=purge_bars,
    )
    summary.n_combinations = len(splits)

    if not splits:
        logger.warning("CPCV: no valid splits generated")
        return summary

    logger.info(
        f"CPCV: {len(splits)} combinations from C({n_groups},{n_test_groups}), "
        f"purge={purge_bars} bars"
    )

    # Count search space size for DSR
    from itertools import product as iter_product

    sp = search_space
    n_configs = sum(
        1
        for ema_s, ema_m, ema_l, _, _, _ in iter_product(
            sp["ema_s"],
            sp["ema_m"],
            sp["ema_l"],
            sp["atr_sl"],
            sp["atr_tp"],
            sp["adx_trend"],
        )
        if ema_s < ema_m < ema_l
    )

    # Step 2: Run grid-search + backtest on each combination
    all_oos_sharpes: list[float] = []
    all_oos_trades_pnl: list[float] = []

    # For PBO: collect per-config IS and OOS sharpes across combinations
    # We use a simplified PBO: track best-IS vs OOS rank per fold
    is_sharpes_per_fold: list[list[float]] = []
    oos_sharpes_per_fold: list[list[float]] = []

    t_folds_start = time.perf_counter()

    for fold_idx, (train_idx, test_idx) in enumerate(splits):
        t_fold = time.perf_counter()
        train_df = df.iloc[train_idx].reset_index(drop=True)
        test_df = df.iloc[test_idx].reset_index(drop=True)

        # Grid search on train set
        best_params, train_result, train_score = _grid_search(train_df, search_space)

        if best_params is None or train_result is None:
            continue

        # Evaluate best params on test set
        test_result = run_backtest(test_df, best_params)
        if test_result is None:
            continue

        fold = CPCVFold(
            fold_idx=fold_idx,
            train_sharpe=train_result.sharpe,
            test_sharpe=test_result.sharpe,
            test_trades=test_result.num_trades,
            best_params=best_params,
            test_pnl_pct=test_result.pnl_pct,
        )
        summary.folds.append(fold)
        all_oos_sharpes.append(test_result.sharpe)

        # Collect trade PnLs for DSR moment calculation
        for t in test_result.trades:
            all_oos_trades_pnl.append(t.pnl_pct)

        # For PBO: evaluate ALL configs on this fold's train and test
        # (lightweight: we already have best, just track a few alternatives)
        if fold_idx < 15:  # limit PBO computation to first 15 folds
            fold_is_sharpes = []
            fold_oos_sharpes = []
            for ema_s, ema_m, ema_l, atr_sl, atr_tp, adx in iter_product(
                sp["ema_s"],
                sp["ema_m"],
                sp["ema_l"],
                sp["atr_sl"],
                sp["atr_tp"],
                sp["adx_trend"],
            ):
                if not (ema_s < ema_m < ema_l):
                    continue
                p = BacktestParams(
                    ema_s=ema_s,
                    ema_m=ema_m,
                    ema_l=ema_l,
                    atr_sl_mult=atr_sl,
                    atr_tp_mult=atr_tp,
                    adx_trend=float(adx),
                )
                is_res = run_backtest(train_df, p)
                oos_res = run_backtest(test_df, p)
                fold_is_sharpes.append(is_res.sharpe if is_res else -999.0)
                fold_oos_sharpes.append(oos_res.sharpe if oos_res else -999.0)

            if fold_is_sharpes:
                is_sharpes_per_fold.append(fold_is_sharpes)
                oos_sharpes_per_fold.append(fold_oos_sharpes)

        fold_elapsed = time.perf_counter() - t_fold
        if (fold_idx + 1) % 5 == 0:
            logger.debug(
                f"CPCV: completed {fold_idx + 1}/{len(splits)} folds "
                f"(last fold {fold_elapsed:.1f}s)"
            )

    # Step 3: Aggregate OOS metrics
    if not all_oos_sharpes:
        logger.warning("CPCV: no valid folds produced")
        return summary

    oos_arr = np.array(all_oos_sharpes)
    summary.avg_oos_sharpe = float(np.mean(oos_arr))
    summary.median_oos_sharpe = float(np.median(oos_arr))
    summary.oos_sharpe_std = float(np.std(oos_arr))
    summary.pct_10_oos_sharpe = float(np.percentile(oos_arr, 10))
    summary.total_oos_trades = sum(f.test_trades for f in summary.folds)

    # Step 4: Compute Deflated Sharpe Ratio
    pnl_arr = np.array(all_oos_trades_pnl) if all_oos_trades_pnl else np.array([0.0])
    from scipy.stats import skew, kurtosis

    sk = float(skew(pnl_arr)) if len(pnl_arr) > 3 else 0.0
    kt = float(kurtosis(pnl_arr, fisher=False)) if len(pnl_arr) > 4 else 3.0

    summary.dsr = compute_deflated_sharpe_ratio(
        observed_sr=summary.median_oos_sharpe,
        n_trials=n_configs,
        n_obs=len(pnl_arr),
        skewness=sk,
        kurtosis=kt,
    )

    # Step 5: Compute PBO
    if is_sharpes_per_fold and oos_sharpes_per_fold:
        summary.pbo = compute_pbo(is_sharpes_per_fold, oos_sharpes_per_fold)
    else:
        summary.pbo = 1.0

    # Step 6: Verdict
    # Robust if: DSR > 0.50 (statistically significant) AND PBO < 0.50 (not overfit)
    # AND median OOS Sharpe > -0.5 (not deeply unprofitable)
    summary.is_robust = (
        summary.dsr > 0.50 and summary.pbo < 0.50 and summary.median_oos_sharpe > -0.5
    )

    t_total = time.perf_counter() - t_start
    t_folds_total = time.perf_counter() - t_folds_start

    logger.info(
        f"CPCV result: folds={len(summary.folds)} "
        f"median_sharpe={summary.median_oos_sharpe:.2f} "
        f"p10_sharpe={summary.pct_10_oos_sharpe:.2f} "
        f"DSR={summary.dsr:.3f} PBO={summary.pbo:.3f} "
        f"robust={summary.is_robust}"
    )
    logger.debug(
        f"CPCV timing: total={t_total:.1f}s folds={t_folds_total:.1f}s "
        f"avg_fold={t_folds_total / max(len(splits), 1):.2f}s"
    )

    return summary


# ── 15m Adaptive CPCV (fixed params — no grid search) ────────────────────────


@dataclass
class AdaptiveCPCVFold:
    """Result of a single CPCV fold for the 15m adaptive strategy."""

    fold_idx: int
    test_sharpe: float
    test_trades: int
    trend_trades: int
    mr_trades: int
    test_pnl_pct: float = 0.0


@dataclass
class AdaptiveCPCVSummary:
    """Aggregated CPCV result for 15m adaptive strategy."""

    folds: list[AdaptiveCPCVFold] = field(default_factory=list)
    n_combinations: int = 0
    avg_oos_sharpe: float = 0.0
    median_oos_sharpe: float = 0.0
    oos_sharpe_std: float = 0.0
    pct_10_oos_sharpe: float = 0.0
    total_oos_trades: int = 0
    dsr: float = 0.0
    pbo: float = 1.0
    is_robust: bool = False


def cpcv_validate_adaptive(
    df: pd.DataFrame,
    n_groups: int = 8,
    n_test_groups: int = 2,
    purge_bars: int = 96,
) -> AdaptiveCPCVSummary:
    """
    CPCV validation for the 15m adaptive strategy (FIXED params).

    Since there is only 1 configuration (no grid search), this is much simpler:
    - Split data into CPCV folds
    - Run the fixed adaptive backtest on each test set
    - Aggregate OOS metrics + DSR (with n_trials=1 → minimal penalty)

    PBO is simplified: fraction of folds with negative Sharpe.
    """
    from futures_monitor.backtest_adaptive import run_adaptive_backtest

    t_start = time.perf_counter()

    summary = AdaptiveCPCVSummary(n_combinations=0)

    splits = _generate_cpcv_splits(
        n_bars=len(df),
        n_groups=n_groups,
        n_test_groups=n_test_groups,
        purge_bars=purge_bars,
    )
    summary.n_combinations = len(splits)

    if not splits:
        logger.warning("CPCV-15m: no valid splits generated")
        return summary

    logger.info(
        f"CPCV-15m: {len(splits)} combinations from C({n_groups},{n_test_groups}), "
        f"purge={purge_bars} bars, fixed params (n_trials=1)"
    )

    all_oos_sharpes: list[float] = []
    all_oos_trades_pnl: list[float] = []

    for fold_idx, (_train_idx, test_idx) in enumerate(splits):
        t_fold = time.perf_counter()
        test_df = df.iloc[test_idx].reset_index(drop=True)

        # No grid search — run fixed strategy directly on test set
        result = run_adaptive_backtest(test_df)
        if result is None:
            continue

        fold = AdaptiveCPCVFold(
            fold_idx=fold_idx,
            test_sharpe=result.sharpe,
            test_trades=result.num_trades,
            trend_trades=result.trend_trades,
            mr_trades=result.mr_trades,
            test_pnl_pct=result.pnl_pct,
        )
        summary.folds.append(fold)
        all_oos_sharpes.append(result.sharpe)

        for t in result.trades:
            all_oos_trades_pnl.append(t.pnl_pct)

        fold_elapsed = time.perf_counter() - t_fold
        if (fold_idx + 1) % 7 == 0:
            logger.debug(
                f"CPCV-15m: completed {fold_idx + 1}/{len(splits)} folds "
                f"(last fold {fold_elapsed:.1f}s)"
            )

    if not all_oos_sharpes:
        logger.warning("CPCV-15m: no valid folds produced")
        return summary

    oos_arr = np.array(all_oos_sharpes)
    summary.avg_oos_sharpe = float(np.mean(oos_arr))
    summary.median_oos_sharpe = float(np.median(oos_arr))
    summary.oos_sharpe_std = float(np.std(oos_arr))
    summary.pct_10_oos_sharpe = float(np.percentile(oos_arr, 10))
    summary.total_oos_trades = sum(f.test_trades for f in summary.folds)

    # DSR with n_trials=1 (fixed params → no multiple-testing penalty)
    pnl_arr = np.array(all_oos_trades_pnl) if all_oos_trades_pnl else np.array([0.0])
    from scipy.stats import skew, kurtosis

    sk = float(skew(pnl_arr)) if len(pnl_arr) > 3 else 0.0
    kt = float(kurtosis(pnl_arr, fisher=False)) if len(pnl_arr) > 4 else 3.0

    summary.dsr = compute_deflated_sharpe_ratio(
        observed_sr=summary.median_oos_sharpe,
        n_trials=1,
        n_obs=len(pnl_arr),
        skewness=sk,
        kurtosis=kt,
    )

    # Simplified PBO: fraction of folds with negative Sharpe
    if all_oos_sharpes:
        summary.pbo = float(np.mean(np.array(all_oos_sharpes) < 0))
    else:
        summary.pbo = 1.0

    summary.is_robust = (
        summary.dsr > 0.50 and summary.pbo < 0.50 and summary.median_oos_sharpe > -0.5
    )

    t_total = time.perf_counter() - t_start
    logger.info(
        f"CPCV-15m result: folds={len(summary.folds)} "
        f"median_sharpe={summary.median_oos_sharpe:.2f} "
        f"p10_sharpe={summary.pct_10_oos_sharpe:.2f} "
        f"DSR={summary.dsr:.3f} PBO={summary.pbo:.3f} "
        f"robust={summary.is_robust}"
    )
    logger.debug(f"CPCV-15m timing: total={t_total:.1f}s")

    return summary
