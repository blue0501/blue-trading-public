"""
coin_scanner.py — 动态选币模块

每天自动：
1. 拉 Bitget 合约成交量排行榜 TOP 20
2. 过滤流动性（24h 成交量 > MIN_VOLUME_USDT）
3. 对每个候选币跑 58天 1H 回测，用固定搜索空间找最优参数
4. 按综合得分排序，选出得分 > MIN_SCORE 的 TOP N
5. Walk-forward 验证（Binance 180天），踢掉过拟合币种
6. 写入 active_coins.json
7. 发 Telegram 通知

独立运行：python -m futures_monitor.coin_scanner
"""

from __future__ import annotations

import json
import logging
import os
import time
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from itertools import product
from typing import Any

import pandas as pd
import requests

from futures_monitor.backtest_engine import (
    BacktestParams,
    run_backtest,
    SEARCH_SPACE,
)

logger = logging.getLogger(__name__)

# ── Constants ────────────────────────────────────────────────────────────────
MIN_VOLUME_USDT = 50_000_000  # 24h 成交额 > 5000万 USDT
MAX_CANDIDATES = 20  # 从排行榜取前20
TOP_N_COINS = 8  # 最多选8个币
WF_VALIDATION_DAYS = 180  # walk-forward 拉取天数 (Binance)
WF_TRAIN_DAYS = 40  # walk-forward 训练窗口
WF_TEST_DAYS = 18  # walk-forward 测试窗口
MIN_SCORE = 0.5  # 综合得分门槛
MIN_TRADES = 10  # 最少交易笔数
DATA_DAYS = 58  # 回测窗口

CONFIG_PATH = os.path.join(os.path.dirname(__file__), "active_coins.json")

# ── Leaderboard fetch ─────────────────────────────────────────────────────────

TICKERS_URL = (
    "https://api.bitget.com/api/v2/mix/market/tickers?productType=USDT-FUTURES"
)
LEVERAGE_KEYWORDS = {"UP", "DOWN", "BULL", "BEAR"}


def fetch_candidates() -> list[dict]:
    """Step 1: Fetch leaderboard, filter, sort by volume, return top MAX_CANDIDATES."""
    resp = requests.get(TICKERS_URL, timeout=15)
    resp.raise_for_status()
    data = resp.json()
    tickers = data.get("data", [])

    filtered = []
    for t in tickers:
        symbol: str = t.get("symbol", "")
        if not symbol.endswith("USDT"):
            continue
        # Filter out leverage tokens
        token = symbol.replace("USDT", "")
        if any(kw in token.upper() for kw in LEVERAGE_KEYWORDS):
            continue
        try:
            vol = float(t.get("usdtVolume", 0) or 0)
        except (ValueError, TypeError):
            continue
        if vol < MIN_VOLUME_USDT:
            continue
        filtered.append({"symbol": symbol, "token": token, "usdtVolume": vol})

    filtered.sort(key=lambda x: x["usdtVolume"], reverse=True)
    return filtered[:MAX_CANDIDATES]


# ── Candle fetch ──────────────────────────────────────────────────────────────


_shared_markets: dict | None = None


def _get_exchange():
    """Create a ccxt.bitget instance, reusing cached markets data to avoid repeated load_markets."""
    import ccxt

    global _shared_markets
    exchange = ccxt.bitget()
    if _shared_markets is None:
        exchange.load_markets()
        _shared_markets = exchange.markets
    else:
        exchange.markets = _shared_markets
        exchange.markets_by_id = ccxt.Exchange.index_by(list(_shared_markets.values()), "id")  # type: ignore
    return exchange


def _fetch_with_retry(exchange, ccxt_symbol: str, **kwargs) -> list:
    """Fetch OHLCV with retry on rate limit (429)."""
    max_retries = 3
    for attempt in range(max_retries):
        try:
            return exchange.fetch_ohlcv(ccxt_symbol, **kwargs)
        except Exception as e:
            if "429" in str(e) or "rate" in str(e).lower():
                wait = 2**attempt  # 1s, 2s, 4s
                logger.warning(f"Rate limited on {ccxt_symbol}, retry in {wait}s")
                time.sleep(wait)
            else:
                raise
    return []


def fetch_ohlcv(symbol: str, days: int = DATA_DAYS) -> pd.DataFrame | None:
    """Fetch 1H OHLCV for last `days` days using ccxt."""
    try:
        exchange = _get_exchange()
        since_ms = int((time.time() - days * 86400) * 1000)
        all_bars: list[list] = []
        limit = 1000
        current_since = since_ms
        token = symbol.replace("USDT", "")
        ccxt_symbol = f"{token}/USDT:USDT"
        while True:
            bars = _fetch_with_retry(
                exchange, ccxt_symbol, timeframe="1h", since=current_since, limit=limit
            )
            if not bars:
                break
            all_bars.extend(bars)
            if len(bars) < limit:
                break
            current_since = bars[-1][0] + 1

        if not all_bars:
            return None

        df = pd.DataFrame(
            all_bars, columns=["ts", "open", "high", "low", "close", "volume"]
        )
        for col in ["open", "high", "low", "close", "volume"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df.dropna(subset=["close"]).sort_values("ts").reset_index(drop=True)
        return df
    except Exception as e:
        logger.error(f"Failed to fetch OHLCV for {symbol}: {e}")
        return None


# ── Parameter search (uses unified backtest_engine) ──────────────────────────


def scan_coin(symbol: str, token: str) -> dict[str, Any] | None:
    """
    Fetch candles for symbol, grid-search parameters, return best result dict
    or None if coin doesn't pass filters.
    """
    df = fetch_ohlcv(symbol)
    if df is None or len(df) < 100:
        logger.warning(f"[{symbol}] Not enough candle data, skipping")
        return None

    best_score = -1e9
    best_params: BacktestParams | None = None
    best_result = None

    sp = SEARCH_SPACE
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

    if best_params is None or best_result is None:
        logger.info(f"[{symbol}] No valid backtest results, skip")
        return None
    if best_score < MIN_SCORE:
        logger.info(
            f"[{symbol}] Best score={best_score:.4f} < MIN_SCORE={MIN_SCORE}, skip"
        )
        return None
    if best_result.num_trades < MIN_TRADES:
        logger.info(
            f"[{symbol}] trades={best_result.num_trades} < MIN_TRADES={MIN_TRADES}, skip"
        )
        return None

    return {
        "symbol": symbol,
        "token": token,
        "score": round(best_score, 4),
        "score_version": "v2",
        "strategy_type": "1h",  # default; may be upgraded to hmm_15m by WF validation
        **best_params.to_dict(),
        "backtest": {
            "pnl_pct": best_result.pnl_pct,
            "sharpe": best_result.sharpe,
            "max_dd": best_result.max_dd,
            "win_rate": best_result.win_rate,
            "trades": best_result.num_trades,
            "data_days": DATA_DAYS,
        },
    }


# ── Telegram notification ─────────────────────────────────────────────────────


def _send_telegram(bot_token: str, chat_id: str, text: str) -> None:
    url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
    try:
        resp = requests.post(url, json={"chat_id": chat_id, "text": text}, timeout=10)
        resp.raise_for_status()
        logger.info("Telegram 选币通知已发送")
    except Exception as e:
        logger.error(f"Telegram send failed: {e}")


def _build_notification(
    passed: list[dict],
    truncated: list[dict],
    failed: list[str],
    total: int,
    overfit: list[str] | None = None,
) -> str:
    lines = [
        f"🔍 每日选币扫描完成 (CPCV validated)",
        f"检查 {total} 个候选 → 入选 {len(passed)} 个 (TOP_N={TOP_N_COINS})",
        "",
        "✅ 入选币种：",
    ]
    strategy_labels = {
        "1h": "1H趋势",
        "hmm_15m": "HMM+15m",
        "15m_adaptive": "15m自适应",
    }
    for i, coin in enumerate(passed, 1):
        bt = coin.get("backtest", {})
        pnl = bt.get("pnl_pct", 0)
        pnl_str = f"+{pnl:.2f}%" if pnl >= 0 else f"{pnl:.2f}%"
        st = coin.get("strategy_type", "1h")
        st_label = strategy_labels.get(st, st)
        lines.append(
            f"{i}. {coin['token']} [{st_label}]  "
            f"得分:{coin['score']}  PnL:{pnl_str}  Sharpe:{bt.get('sharpe', 0):.2f}"
        )
    if overfit:
        lines.append("")
        lines.append(f"🚫 CPCV 淘汰: {', '.join(overfit)}")
    if truncated:
        lines.append("")
        trunc_str = ", ".join(f"{c['token']}({c['score']})" for c in truncated)
        lines.append(f"⚠️ 达标但超出TOP_N限制: {trunc_str}")
    if failed:
        lines.append("")
        failed_str = " ".join(failed[:10])
        if len(failed) > 10:
            failed_str += f" ...({len(failed) - 10}更多)"
        lines.append(f"❌ 未入选: {failed_str}")
    return "\n".join(lines)


# ── CPCV validation filter (replaces walk-forward) ──────────────────────────


def _cpcv_validate(
    token: str,
    coin_params: dict | None = None,
    prefetched_df: pd.DataFrame | None = None,
) -> tuple[bool, str]:
    """Validate a token using CPCV + DSR + PBO (replaces walk-forward).

    Uses Combinatorial Purged Cross-Validation to generate multiple backtest
    paths, then applies Deflated Sharpe Ratio (multiple-testing correction) and
    Probability of Backtest Overfitting to make a statistically robust decision.

    Decision logic (3-tier, based on statistical metrics not hard thresholds):
      1. Robust (DSR>0.50 + PBO<0.50 + median_sharpe>-0.5) → PASS "1h"
      2. Marginal (DSR>0.30 + PBO<0.70 + median_sharpe>-1.0) → PASS "hmm_15m"
      3. Otherwise → REJECT

    Returns (passed: bool, strategy_type: str).
    """
    try:
        from futures_monitor.walk_forward import _fetch_data
        from futures_monitor.cpcv_validation import cpcv_validate

        # Build search space: fix EMA from coin_scanner, search ATR/TP
        cpcv_space = {
            "ema_s": [coin_params.get("ema_s", 8)] if coin_params else [8, 13],
            "ema_m": [coin_params.get("ema_m", 34)] if coin_params else [34],
            "ema_l": [coin_params.get("ema_l", 89)] if coin_params else [89],
            "atr_sl": [1.5, 2.0, 2.5],
            "atr_tp": [2.5, 3.0, 3.5, 4.0],
            "adx_trend": [20],
        }

        df_1h = prefetched_df
        if df_1h is None:
            df_1h = _fetch_data(token, WF_VALIDATION_DAYS, exchange_id="binance")
        if df_1h is None or len(df_1h) < 500:
            logger.warning(
                f"[CPCV][{token}] Not enough Binance data, skipping validation"
            )
            return True, "1h"

        # Run CPCV: C(6,2)=15 combinations, 24-bar purge (1 day at 1H)
        summary = cpcv_validate(
            df_1h,
            search_space=cpcv_space,
            n_groups=6,
            n_test_groups=2,
            purge_bars=24,
        )

        logger.info(
            f"[CPCV][{token}] 1H: folds={len(summary.folds)} "
            f"oos_trades={summary.total_oos_trades} "
            f"median_sharpe={summary.median_oos_sharpe:.2f} "
            f"p10_sharpe={summary.pct_10_oos_sharpe:.2f} "
            f"DSR={summary.dsr:.3f} PBO={summary.pbo:.3f} "
            f"robust={summary.is_robust}"
        )

        # Tier 1: Robust — statistically significant edge
        if summary.is_robust:
            return True, "1h"

        # Tier 2: Marginal — weak signal, use HMM filter to improve
        if (
            summary.dsr > 0.30
            and summary.pbo < 0.70
            and summary.median_oos_sharpe > -1.0
        ):
            logger.info(
                f"[CPCV][{token}] Marginal (DSR={summary.dsr:.3f}, "
                f"PBO={summary.pbo:.3f}), using hmm_15m"
            )
            return True, "hmm_15m"

        # Tier 3: 1H failed — try 15m adaptive (fixed params, no optimization)
        logger.info(
            f"[CPCV][{token}] 1H no edge (DSR={summary.dsr:.3f}, "
            f"PBO={summary.pbo:.3f}), trying 15m adaptive..."
        )
        return _cpcv_validate_15m(token, prefetched_df)

    except Exception as e:
        logger.error(f"[CPCV][{token}] Validation failed: {e}")
        return True, "1h"


def _cpcv_validate_15m(
    token: str,
    prefetched_df_1h: pd.DataFrame | None = None,
) -> tuple[bool, str]:
    """Validate token with 15m adaptive strategy (fixed params) via CPCV.

    Since ALL parameters are fixed (n_trials=1), DSR has zero multiple-testing
    penalty. The only question is: does this fixed strategy produce positive
    OOS Sharpe across 15 CPCV paths?

    Fetches 15m data from Binance (180 days = ~17,280 bars).
    """
    try:
        from futures_monitor.walk_forward import _fetch_data
        from futures_monitor.cpcv_validation import cpcv_validate_adaptive

        # Fetch 15m data (4x more bars than 1H)
        df_15m = _fetch_data(
            token, WF_VALIDATION_DAYS, exchange_id="binance", timeframe="15m"
        )
        if df_15m is None or len(df_15m) < 5000:
            logger.warning(
                f"[CPCV][{token}] Not enough 15m data ({len(df_15m) if df_15m is not None else 0} bars), skipping"
            )
            return False, "1h"

        summary = cpcv_validate_adaptive(
            df_15m,
            n_groups=8,  # C(8,2)=28 combinations (more paths for stability)
            n_test_groups=2,
            purge_bars=96,  # 96 × 15m = 24h purge
        )

        logger.info(
            f"[CPCV][{token}] 15m: folds={len(summary.folds)} "
            f"oos_trades={summary.total_oos_trades} "
            f"median_sharpe={summary.median_oos_sharpe:.2f} "
            f"p10_sharpe={summary.pct_10_oos_sharpe:.2f} "
            f"DSR={summary.dsr:.3f} PBO={summary.pbo:.3f} "
            f"trend_trades={sum(f.trend_trades for f in summary.folds)} "
            f"mr_trades={sum(f.mr_trades for f in summary.folds)} "
            f"robust={summary.is_robust}"
        )

        if summary.is_robust:
            return True, "15m_adaptive"

        # Marginal: still allow if DSR decent and not deeply negative
        if (
            summary.dsr > 0.30
            and summary.pbo < 0.70
            and summary.median_oos_sharpe > -0.5
        ):
            logger.info(
                f"[CPCV][{token}] 15m marginal (DSR={summary.dsr:.3f}, "
                f"PBO={summary.pbo:.3f}), using 15m_adaptive"
            )
            return True, "15m_adaptive"

        logger.info(
            f"[CPCV][{token}] 15m also failed (DSR={summary.dsr:.3f}, "
            f"PBO={summary.pbo:.3f}), rejecting"
        )
        return False, "1h"

    except Exception as e:
        logger.error(f"[CPCV][{token}] 15m validation failed: {e}")
        return False, "1h"


def _walk_forward_filter(
    selected: list[dict], reserves: list[dict]
) -> tuple[list[dict], list[str]]:
    """Validate selected coins via CPCV (parallel data fetch + parallel compute).
    Returns (validated_coins, rejected_token_names)."""
    from futures_monitor.walk_forward import _fetch_data

    import time as _time

    t_filter_start = _time.perf_counter()

    all_coins = selected + reserves
    tokens = [c["token"] for c in all_coins]
    logger.info(f"=== CPCV 验证 ({len(all_coins)} 币种) ===")

    # Phase 1: Pre-fetch all Binance data in parallel (I/O bound)
    logger.info(
        f"[CPCV] Fetching Binance {WF_VALIDATION_DAYS}d data for {len(tokens)} coins..."
    )
    data_cache: dict[str, pd.DataFrame | None] = {}
    WORKERS = 5

    def _fetch_one(token: str) -> tuple[str, pd.DataFrame | None]:
        return token, _fetch_data(token, WF_VALIDATION_DAYS, exchange_id="binance")

    pool = ThreadPoolExecutor(max_workers=WORKERS)
    try:
        fetch_futures = {pool.submit(_fetch_one, t): t for t in tokens}
        for future in as_completed(fetch_futures):
            token, df = future.result()
            data_cache[token] = df
    finally:
        pool.shutdown(wait=False)
    t_fetch_elapsed = _time.perf_counter() - t_filter_start
    logger.info(f"[CPCV] Data fetched in {t_fetch_elapsed:.1f}s, running validation...")

    # Phase 2: Run CPCV validation in parallel (CPU bound, data already cached)
    results: dict[str, tuple[bool, str]] = {}

    def _validate_one(coin: dict) -> tuple[str, bool, str]:
        token = coin["token"]
        passed, strategy_type = _cpcv_validate(
            token, coin_params=coin, prefetched_df=data_cache.get(token)
        )
        return token, passed, strategy_type

    pool = ThreadPoolExecutor(max_workers=WORKERS)
    try:
        futures_map = {pool.submit(_validate_one, c): c for c in all_coins}
        for future in as_completed(futures_map):
            token, passed, strategy_type = future.result()
            results[token] = (passed, strategy_type)
    finally:
        pool.shutdown(wait=False)

    # Build validated list: first from selected, then fill from reserves
    validated: list[dict] = []
    rejected_tokens: list[str] = []

    for coin in selected:
        token = coin["token"]
        passed, strategy_type = results.get(token, (True, "1h"))
        coin["strategy_type"] = strategy_type
        if passed:
            st_label = f" [{strategy_type}]" if strategy_type != "1h" else ""
            logger.info(f"[CPCV][{token}] PASS{st_label}")
            validated.append(coin)
        else:
            logger.info(f"[CPCV][{token}] REJECTED")
            rejected_tokens.append(token)

    for coin in reserves:
        if len(validated) >= TOP_N_COINS:
            break
        token = coin["token"]
        passed, strategy_type = results.get(token, (True, "1h"))
        coin["strategy_type"] = strategy_type
        if passed:
            st_label = f" [{strategy_type}]" if strategy_type != "1h" else ""
            logger.info(f"[CPCV][{token}] 替补 PASS{st_label}")
            validated.append(coin)
        else:
            logger.info(f"[CPCV][{token}] 替补 REJECTED")
            rejected_tokens.append(token)

    if rejected_tokens:
        logger.info(f"CPCV 淘汰: {', '.join(rejected_tokens)}")

    t_filter_total = _time.perf_counter() - t_filter_start
    logger.debug(
        f"[CPCV] 验证总耗时: {t_filter_total:.1f}s "
        f"(fetch={t_fetch_elapsed:.1f}s validate={t_filter_total - t_fetch_elapsed:.1f}s)"
    )

    return validated, rejected_tokens


# ── Main entry point ──────────────────────────────────────────────────────────


def run_scan() -> list[dict]:
    """Full scan pipeline. Returns list of selected coin dicts."""
    logger.info("=== coin_scanner: 开始每日选币扫描 ===")

    # Step 1: Fetch candidates
    candidates = fetch_candidates()
    logger.info(f"候选币种: {len(candidates)} 个")

    passed: list[dict] = []
    failed: list[str] = []

    # Parallel scan — 5 concurrent threads, stays well within Bitget 20 req/s limit
    MAX_WORKERS = 5

    def _scan_one(idx: int, cand: dict) -> tuple[str, str, dict | None]:
        symbol = cand["symbol"]
        token = cand["token"]
        try:
            result = scan_coin(symbol, token)
            return symbol, token, result
        except Exception as e:
            logger.error(f"[{symbol}] 扫描异常: {e}", exc_info=True)
            return symbol, token, None

    # Pre-load markets once before spawning threads (avoids concurrent load_markets)
    try:
        _get_exchange()
        logger.info("Markets pre-loaded for scanner")
    except Exception as e:
        logger.error(f"Failed to pre-load markets: {e}")

    pool = ThreadPoolExecutor(max_workers=MAX_WORKERS)
    try:
        scan_futures: dict[Future, dict] = {
            pool.submit(_scan_one, i, c): c for i, c in enumerate(candidates)
        }
        for idx, future in enumerate(as_completed(scan_futures), 1):
            symbol, token, result = future.result()
            if result:
                passed.append(result)
                score = result["score"]
                pnl = result["backtest"]["pnl_pct"]
                logger.info(
                    f"[{idx}/{len(candidates)}] {symbol} PASSED score={score} pnl={pnl}"
                )
            else:
                failed.append(token)
                logger.info(f"[{idx}/{len(candidates)}] {symbol} 未入选")
    finally:
        pool.shutdown(wait=False)

    # Sort by score descending, take top N
    passed.sort(key=lambda x: x["score"], reverse=True)
    pre_wf = passed[:TOP_N_COINS]
    truncated = passed[TOP_N_COINS:]
    if truncated:
        names = ", ".join(c["token"] for c in truncated)
        logger.info(
            f"TOP_N_COINS={TOP_N_COINS} 限制，淘汰 {len(truncated)} 个: {names}"
        )

    # Step 2.5: Walk-forward validation (Binance 180d) — filter out overfit coins
    selected, overfit = _walk_forward_filter(pre_wf, truncated)

    # Step 3: Write active_coins.json
    output = {
        "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S"),
        "scan_summary": {
            "candidates_checked": len(candidates),
            "passed": len(selected),
            "overfit_filtered": len(overfit),
            "failed": len(candidates) - len(selected) - len(overfit),
        },
        "coins": selected,
    }
    with open(CONFIG_PATH, "w") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    logger.info(f"active_coins.json 已更新，入选 {len(selected)} 个币种")

    # Step 4: Telegram notification
    bot_token = os.environ.get("TELEGRAM_BOT_TOKEN", "")
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "")
    if bot_token and chat_id:
        msg = _build_notification(
            selected, truncated, failed, len(candidates), overfit=overfit
        )
        _send_telegram(bot_token, chat_id, msg)
    else:
        logger.warning("TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID 未配置，跳过通知")

    return selected


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
    run_scan()
