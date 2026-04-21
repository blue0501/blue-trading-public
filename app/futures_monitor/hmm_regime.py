"""
hmm_regime.py — HMM-based market regime detection.

Uses a 2-state Gaussian HMM trained on log returns + rolling volatility
to classify the market as either:
  - State 0: Trending (low volatility) → favorable for trend-following
  - State 1: Choppy (high volatility) → avoid trading

Retraining schedule: once per day during daily_optimize cycle.
Prediction: on every 15m candle close, predict current regime.

References:
  - QuantStart: Market Regime Detection using HMM in QSTrader
  - QuantInsti: Regime-Specific Trading (Sharpe 1.16 → 1.76 with HMM)
  - Giudici & Pagnottoni (2020): HMM for crypto regime changes
"""

from __future__ import annotations

import logging
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ── Constants ──────────────────────────────────────────────────────────────────
N_STATES = 3  # bull / bear / high-vol
VOL_WINDOW = 20  # Rolling volatility lookback (bars)
TRAIN_BARS = 2000  # Train on last N bars (use 1H data: ~83 days)

_MODEL_DIR = Path(__file__).parent


def _model_path(token: str = "") -> Path:
    """Per-token model path: hmm_model_SOL.pkl, hmm_model_ETH.pkl, etc."""
    if token:
        return _MODEL_DIR / f"hmm_model_{token}.pkl"
    return _MODEL_DIR / "hmm_model.pkl"


class MarketRegimeDetector:
    """3-state HMM for market regime detection (per-token)."""

    def __init__(self, token: str = "") -> None:
        self.token = token
        self.model = None
        self._bull_state: int = 0
        self._bear_state: int = 1
        self._neutral_state: int = 2
        self._fitted = False

    def train(self, df: pd.DataFrame) -> dict:
        """
        Train 3-state HMM on 1H OHLCV DataFrame.
        States are classified by mean return: bull (highest), bear (lowest), neutral.
        Returns training summary dict.
        """
        from hmmlearn.hmm import GaussianHMM

        features = self._extract_features(df)
        if features is None or len(features) < 100:
            logger.warning("Not enough data to train HMM")
            return {"status": "failed", "reason": "insufficient data"}

        X = features[["log_ret", "volatility", "atr_pct"]].values[-TRAIN_BARS:]

        model = GaussianHMM(
            n_components=N_STATES,
            covariance_type="full",
            n_iter=1000,
            random_state=42,
        )
        model.fit(X)

        # Classify states by mean return
        states = model.predict(X)
        state_mean_ret = []
        for s in range(N_STATES):
            mask = states == s
            mean_ret = X[mask, 0].mean() if mask.any() else 0
            state_mean_ret.append(mean_ret)

        # bull = highest mean return, bear = lowest, neutral = middle
        sorted_states = np.argsort(state_mean_ret)
        self._bear_state = int(sorted_states[0])
        self._bull_state = int(sorted_states[-1])
        self._neutral_state = int(sorted_states[1]) if N_STATES == 3 else -1

        self.model = model
        self._fitted = True

        # Stats
        state_info = {}
        for s in range(N_STATES):
            mask = states == s
            pct = mask.mean() * 100
            mr = X[mask, 0].mean() * 100
            label = (
                "bull"
                if s == self._bull_state
                else "bear" if s == self._bear_state else "neutral"
            )
            state_info[label] = {"pct": round(pct, 1), "avg_ret": round(mr, 3)}

        logger.info(f"HMM trained (3-state): {state_info}")

        return {"status": "ok", "states": state_info}

    def predict(self, df: pd.DataFrame) -> int:
        """
        Predict current regime from recent OHLCV data.
        Returns: 1 = bull, -1 = bear, 0 = neutral/no-trade.
        """
        if not self._fitted or self.model is None:
            return 0

        features = self._extract_features(df)
        if features is None or len(features) < VOL_WINDOW + 5:
            return 0

        X = features[["log_ret", "volatility", "atr_pct"]].values
        states = self.model.predict(X)
        return self._map_state(states[-1])

    def predict_array(self, df: pd.DataFrame) -> np.ndarray:
        """
        Predict regime for every bar. Returns array: 1=bull, -1=bear, 0=neutral.
        Used by backtest engine.
        """
        if not self._fitted or self.model is None:
            return np.zeros(len(df), dtype=int)

        features = self._extract_features(df)
        if features is None:
            return np.zeros(len(df), dtype=int)

        X = features[["log_ret", "volatility", "atr_pct"]].values
        states = self.model.predict(X)
        mapped = np.array([self._map_state(s) for s in states])

        # Pad beginning (NaN from rolling)
        pad_size = len(df) - len(mapped)
        return np.concatenate([np.zeros(pad_size, dtype=int), mapped])

    def _map_state(self, state: int) -> int:
        """Map HMM state to trading signal: 1=bull, -1=bear, 0=neutral."""
        if state == self._bull_state:
            return 1
        elif state == self._bear_state:
            return -1
        else:
            return 0

    def save(self, path: Path | None = None) -> None:
        """Serialize model to disk."""
        path = path or _model_path(self.token)
        if not self._fitted:
            logger.warning("Cannot save unfitted model")
            return
        with open(path, "wb") as f:
            pickle.dump(
                {
                    "model": self.model,
                    "bull_state": self._bull_state,
                    "bear_state": self._bear_state,
                    "neutral_state": self._neutral_state,
                },
                f,
            )
        logger.info(f"HMM model saved to {path}")

    def load(self, path: Path | None = None) -> bool:
        """Load model from disk. Returns True if successful."""
        path = path or _model_path(self.token)
        if not path.exists():
            return False
        try:
            with open(path, "rb") as f:
                data = pickle.load(f)
            self.model = data["model"]
            self._bull_state = data["bull_state"]
            self._bear_state = data["bear_state"]
            self._neutral_state = data["neutral_state"]
            self._fitted = True
            logger.info(f"HMM model loaded from {path}")
            return True
        except Exception as e:
            logger.error(f"Failed to load HMM model: {e}")
            return False

    @property
    def is_fitted(self) -> bool:
        return self._fitted

    @staticmethod
    def _extract_features(df: pd.DataFrame) -> pd.DataFrame | None:
        """Extract log returns + rolling volatility + ATR% from OHLCV."""
        required = {"close", "high", "low"}
        if not required.issubset(df.columns) or len(df) < VOL_WINDOW + 5:
            return None
        features = pd.DataFrame(index=df.index)
        features["log_ret"] = np.log(df["close"] / df["close"].shift(1))
        features["volatility"] = features["log_ret"].rolling(VOL_WINDOW).std()
        features["atr_pct"] = (df["high"] - df["low"]) / df["close"]
        return features.dropna()
