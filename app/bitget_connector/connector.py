import logging
from os import environ
import requests
from datetime import datetime, timedelta
import time
import numpy as np
import math
from typing import Literal, Any, Optional, Dict
from decimal import Decimal, ROUND_DOWN
import random
import pandas as pd
import ta


from bitget_connector.models import (
    BitgetCandleResponse,
    CryptoFuturesCandle,
    BitgetCandleWithSymbolResponse,
    ProcessAIKlineResponse,
    ProcessAIKlineModel,
    FuturesAccountInformation,
    SpotAssetsModel,
    SpotTradeOrderModel,
    FundingRateHistoryModel,
    FundingRateModel,
    TrackingList,
    TrackingItem,
    PositionInfo,
    FuturesFillListModel,
    FuturesFillOrderHistoryModel,
    BaseBitgetResponse,
    PlaceSpotOrderResponse,
    CoinBaseInformation,
    FuturesContractInformation,
    SetTPSLResponse,
    HistoryContractPositionsModel,
    ContractTickerModel,
    SpotOrderBookModel,
    MarketFillModel,
    MarketMergeDepthModel,
    PriceDepthModel,
)
from bitget_connector.sign import BitgetSigner

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


class BitgetConnector:
    def __init__(
        self,
        api_key: str | None = None,
        api_secret: str | None = None,
        passphrase: str | None = None,
    ):
        if not api_key:
            self.api_key = environ.get("BITGET_ACCESS_KEY")
        else:
            self.api_key = api_key
        if not api_secret:
            self.api_secret = environ.get("BITGET_SECRET_KEY")
        else:
            self.api_secret = api_secret
        if not passphrase:
            self.passphrase = environ.get("BITGET_ACCESS_PASSPHRASE")
        else:
            self.passphrase = passphrase
        self.base_url = "https://api.bitget.com/api/v2"
        self.base_bitget_url = "https://api.bitget.com"
        self.signer = BitgetSigner(self.api_secret)

    def request_with_retry_candle_response(
        self, method: str, url: str, headers: dict = None, params: dict = None
    ) -> BitgetCandleResponse:
        """
        Helper method to make API requests with retry logic.
        """
        headers = headers or {}
        params = params or {}
        retry_count = 0
        max_retries = 5
        logger.info(f"Making {method} request to {url} and params: {params}")
        for _ in range(max_retries):
            response = requests.request(method, url, headers=headers, params=params)
            if response.status_code == 200:
                response_json = response.json()
                # item is a list of data
                # {
                #     "code": "00000",
                #     "msg": "success",
                #     "requestTime": 1695865615662,
                #     "data": [
                #         [
                #             "1695835800000",
                #             "26210.5",
                #             "26210.5",
                #             "26194.5",
                #             "26194.5",
                #             "26.26",
                #             "687897.63"
                #         ],
                #         [
                #             "1695836100000",
                #             "26194.5",
                #             "26194.5",
                #             "26171",
                #             "26171",
                #             "17.98",
                #             "470618.72"
                #         ]
                #     ]
                # }
                parse_data = response_json.get("data")
                response_data = [
                    CryptoFuturesCandle(
                        timestamp=str(item[0]),
                        open=str(item[1]),
                        high=str(item[2]),
                        low=str(item[3]),
                        close=str(item[4]),
                        volume=str(item[5]),
                        quote_volume=str(item[6]),
                    )
                    for item in parse_data
                ]
                return BitgetCandleResponse(
                    data=response_data,
                    request_time=response_json.get("requestTime"),
                )

            logger.error(
                f"Request failed with status code {response.status_code}. "
                f"Retrying... {retry_count + 1}/{max_retries}"
            )
            retry_count += 1
            # sleep random time between 1 and 3 seconds
            time.sleep(random.uniform(1, 3))
        response.raise_for_status()

    def request_with_retry_base_response(
        self, method: str, url: str, params: dict = None
    ) -> BaseBitgetResponse:
        """
        Helper method to make API requests with retry logic.
        """
        params = params or {}
        retry_count = 0
        max_retries = 5
        timestamp = int(time.time() * 1000)

        # 从完整URL中提取路径部分用于签名
        request_path = url.replace(self.base_bitget_url, "")

        # 根据请求方法处理签名和请求体
        if method.upper() == "POST":
            # POST请求：使用JSON格式发送数据
            signature = self.signer.create_signature_for_post(
                request_path=request_path, body=params, timestamp=timestamp
            )
            headers = {
                "Content-Type": "application/json",
                "ACCESS-KEY": self.api_key,
                "ACCESS-PASSPHRASE": self.passphrase,
                "ACCESS-SIGN": signature,
                "ACCESS-TIMESTAMP": str(timestamp),
            }
            request_kwargs = {"json": params}  # 使用json参数发送数据
            final_url = url
        else:
            # GET请求：使用URL参数
            signature = self.signer.create_signature_for_get(
                request_path=request_path, params=params, timestamp=timestamp
            )
            headers = {
                "Content-Type": "application/json",
                "ACCESS-KEY": self.api_key,
                "ACCESS-PASSPHRASE": self.passphrase,
                "ACCESS-SIGN": signature,
                "ACCESS-TIMESTAMP": str(timestamp),
            }
            # 对于GET请求，参数已经在签名过程中被添加到request_path了
            # 我们需要构建完整的URL但不使用额外的params参数
            if params:
                param_str = self.signer.parse_params_to_str(params)
                final_url = url + param_str
                request_kwargs = {}  # 不使用额外的params参数
            else:
                final_url = url
                request_kwargs = {}

        logger.info(f"Making {method} request to {final_url} and params: {params}")

        for _ in range(max_retries):
            response = requests.request(
                method, final_url, headers=headers, **request_kwargs
            )
            if response.status_code == 200:
                response_json = response.json()
                return BaseBitgetResponse(**response_json)

            logger.error(
                f"Request failed with status code {response.status_code}. {response.text} "
                f"Retrying... {retry_count + 1}/{max_retries}"
            )
            retry_count += 1
            time.sleep(random.uniform(1, 3))
        response.raise_for_status()

    def request_with_retry(
        self, method: str, url: str, params: dict = None
    ) -> list[dict[str, Any]] | dict[str, Any]:
        """
        Helper method to make API requests with retry logic.
        """
        return self.request_with_retry_base_response(
            method=method, url=url, params=params
        ).data

    def get_futures_candle(
        self, symbol: str, window_size: int = 500
    ) -> BitgetCandleWithSymbolResponse:
        """
        curl "https://api.bitget.com/api/v2/mix/market/candles?symbol=BTCUSDT&granularity=5m&limit=100&productType=usdt-futures"
        """
        symbol = symbol.upper()
        if "USDT" not in symbol:
            symbol = f"{symbol}USDT"
        url = f"{self.base_url}/mix/market/candles?symbol={symbol}&granularity=5m&limit={window_size}&productType=usdt-futures"
        headers = {
            "Content-Type": "application/json",
            "X-BG-API-KEY": self.api_key,
            "X-BG-API-PASSPHRASE": self.passphrase,
            "X-BG-API-SIGN": self.api_secret,
        }

        response = self.request_with_retry_candle_response(
            method="GET", url=url, headers=headers
        )
        return BitgetCandleWithSymbolResponse(
            symbol=symbol, data=response.data, request_time=response.request_time
        )

    def get_spot_candle(
        self, symbol: str, window_size: int = 500
    ) -> BitgetCandleWithSymbolResponse:
        """
        curl "https://api.bitget.com/api/v2/spot/market/candles?symbol=BTCUSDT&granularity=5min&startTime=1659076670000&endTime=1659080270000&limit=100"
        """
        symbol = symbol.upper()
        if "USDT" not in symbol:
            symbol = f"{symbol}USDT"
        url = f"{self.base_url}/spot/market/candles?symbol={symbol}&granularity=5min&limit={window_size}"
        headers = {
            "Content-Type": "application/json",
            "X-BG-API-KEY": self.api_key,
            "X-BG-API-PASSPHRASE": self.passphrase,
            "X-BG-API-SIGN": self.api_secret,
        }

        response = self.request_with_retry_candle_response(
            method="GET", url=url, headers=headers
        )
        return BitgetCandleWithSymbolResponse(
            symbol=symbol, data=response.data, request_time=response.request_time
        )

    def enrich_trend_structure(self, df: pd.DataFrame) -> pd.DataFrame:
        # 计算并填充 EMA 指标，确保没有 NaN 值
        df["ema5"] = ta.trend.EMAIndicator(df["close"], window=5).ema_indicator()
        df["ema9"] = ta.trend.EMAIndicator(df["close"], window=9).ema_indicator()
        df["ema13"] = ta.trend.EMAIndicator(df["close"], window=13).ema_indicator()
        df["ema21"] = ta.trend.EMAIndicator(df["close"], window=21).ema_indicator()
        df["ema50"] = ta.trend.EMAIndicator(df["close"], window=50).ema_indicator()
        df["ema100"] = ta.trend.EMAIndicator(df["close"], window=100).ema_indicator()
        df["ema200"] = ta.trend.EMAIndicator(df["close"], window=200).ema_indicator()

        # 计算并填充斜率
        df["ema21_slope"] = df["ema21"].diff().fillna(0)

        bb = ta.volatility.BollingerBands(close=df["close"], window=20, window_dev=2)
        df["bb_upper"] = bb.bollinger_hband().fillna(
            df["close"] * 1.02
        )  # 默认上轨比收盘价高2%
        df["bb_lower"] = bb.bollinger_lband().fillna(
            df["close"] * 0.98
        )  # 默认下轨比收盘价低2%

        df["bb_breakout"] = df.apply(
            lambda row: (
                "upper_breakout"
                if row["close"] > row["bb_upper"]
                else (
                    "lower_breakout"
                    if row["close"] < row["bb_lower"]
                    else "inside_band"
                )
            ),
            axis=1,
        )

        df["volume_ma"] = df["volume"].rolling(window=10).mean().fillna(df["volume"])
        df["volume_trend"] = df.apply(
            lambda row: "rising" if row["volume"] > row["volume_ma"] else "falling",
            axis=1,
        )

        # 将任何剩余的 NaN 值替换为 None (对 JSON 序列化更友好)
        df = df.replace({float("nan"): None})
        df = df.dropna(
            subset=["ema5", "ema9", "ema13", "ema21", "ema50", "ema100", "ema200"]
        )  # 丢弃有NaN的行
        return df

    def add_volume_profile_zones(
        self, df: pd.DataFrame, bins: int = 30
    ) -> pd.DataFrame:
        """
        为K线数据添加 Volume Profile 成交密集区字段（前两个区间）
        输出字段：
        - volume_profile_zone_1: 最大成交量价区中值（最强支撑/阻力）
        - volume_profile_zone_2: 次大成交量价区中值
        """
        price_bins = np.linspace(df["low"].min(), df["high"].max(), bins)
        df["price_bin"] = pd.cut(df["close"], bins=price_bins, include_lowest=True)

        volume_profile = (
            df.groupby("price_bin", observed=False)["volume"]
            .sum()
            .sort_values(ascending=False)
        )
        top_zones = volume_profile.head(2).index

        zones = []
        for zone in top_zones:
            if pd.notna(zone):
                zones.append(self.optimize_number((zone.left + zone.right) / 2))
            else:
                zones.append(None)

        df["volume_profile_zone_1"] = zones[0] if len(zones) > 0 else None
        df["volume_profile_zone_2"] = zones[1] if len(zones) > 1 else None

        df.drop(columns=["price_bin"], inplace=True, errors="ignore")
        return df

    def add_vwap(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        为K线数据添加 VWAP（成交量加权平均价格）字段
        输出字段：
        - vwap: 当前时间段的成交量加权平均价
        """
        typical_price = (df["high"] + df["low"] + df["close"]) / 3
        cumulative_vp = (typical_price * df["volume"]).cumsum()
        cumulative_volume = df["volume"].cumsum()
        df["vwap"] = cumulative_vp / cumulative_volume
        return df

    def add_multi_timeframe_emas(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        为5分钟数据添加15分钟和1小时时间框架的EMA指标
        """
        # 确保数据按时间戳排序
        df = df.sort_values("timestamp").reset_index(drop=True)

        # 将5分钟数据重新采样为15分钟数据 (每3根5分钟K线合并为1根15分钟K线)
        df_15m = df.copy()
        df_15m["timestamp_15m"] = df_15m["timestamp"].dt.floor("15min")
        df_15m_resampled = (
            df_15m.groupby("timestamp_15m")
            .agg(
                {
                    "open": "first",
                    "high": "max",
                    "low": "min",
                    "close": "last",
                    "volume": "sum",
                }
            )
            .reset_index()
        )

        # 计算15分钟EMA
        df_15m_resampled["ema21_15m"] = ta.trend.EMAIndicator(
            df_15m_resampled["close"], window=21
        ).ema_indicator()
        df_15m_resampled["ema50_15m"] = ta.trend.EMAIndicator(
            df_15m_resampled["close"], window=50
        ).ema_indicator()

        # 将5分钟数据重新采样为1小时数据 (每12根5分钟K线合并为1根1小时K线)
        df_1h = df.copy()
        df_1h["timestamp_1h"] = df_1h["timestamp"].dt.floor("1h")
        df_1h_resampled = (
            df_1h.groupby("timestamp_1h")
            .agg(
                {
                    "open": "first",
                    "high": "max",
                    "low": "min",
                    "close": "last",
                    "volume": "sum",
                }
            )
            .reset_index()
        )

        # 计算1小时EMA
        df_1h_resampled["ema21_1h"] = ta.trend.EMAIndicator(
            df_1h_resampled["close"], window=21
        ).ema_indicator()
        df_1h_resampled["ema50_1h"] = ta.trend.EMAIndicator(
            df_1h_resampled["close"], window=50
        ).ema_indicator()

        # 将多时间框架数据映射回原始5分钟数据
        df["timestamp_15m"] = df["timestamp"].dt.floor("15min")
        df["timestamp_1h"] = df["timestamp"].dt.floor("1h")

        # 合并15分钟EMA数据
        df = df.merge(
            df_15m_resampled[["timestamp_15m", "ema21_15m", "ema50_15m"]],
            on="timestamp_15m",
            how="left",
        )

        # 合并1小时EMA数据
        df = df.merge(
            df_1h_resampled[["timestamp_1h", "ema21_1h", "ema50_1h"]],
            on="timestamp_1h",
            how="left",
        )

        # 清理临时列
        df.drop(columns=["timestamp_15m", "timestamp_1h"], inplace=True)

        # 前向填充NaN值
        df["ema21_15m"] = df["ema21_15m"].ffill().fillna(0.0)
        df["ema50_15m"] = df["ema50_15m"].ffill().fillna(0.0)
        df["ema21_1h"] = df["ema21_1h"].ffill().fillna(0.0)
        df["ema50_1h"] = df["ema50_1h"].ffill().fillna(0.0)

        return df

    def preprocess_kline_for_ai(
        self,
        symbol: str,
        window_size: int = 120,
        is_spot: Optional[bool] = False,
        trigger_timestamp: str | None = None,
        trigger_signal: int | None = None,
    ) -> ProcessAIKlineResponse:
        # 获取期货蜡烛数据并转换为 DataFrame
        if is_spot:
            candles = self.get_spot_candle(symbol)
        else:
            candles = self.get_futures_candle(symbol=symbol, window_size=1000)
        latest_price = candles.data[-1].close
        data_dict = [item.model_dump() for item in candles.data]
        df = pd.DataFrame(data_dict)
        # 类型转换
        df["timestamp"] = pd.to_datetime(df["timestamp"].astype(float), unit="ms")
        df["open"] = df["open"].astype(float)
        df["high"] = df["high"].astype(float)
        df["low"] = df["low"].astype(float)
        df["close"] = df["close"].astype(float)
        df["volume"] = df["volume"].astype(float)
        df["quote_volume"] = df["quote_volume"].astype(float)

        # 计算技术指标
        df["rsi"] = ta.momentum.RSIIndicator(df["close"], window=14).rsi()
        df["ma_short"] = ta.trend.SMAIndicator(df["close"], window=5).sma_indicator()
        df["ma_long"] = ta.trend.SMAIndicator(df["close"], window=20).sma_indicator()
        df["amplitude"] = (df["high"] - df["low"]) / df["close"]

        # 计算MACD
        macd_indicator = ta.trend.MACD(
            df["close"], window_slow=26, window_fast=12, window_sign=9
        )
        df["macd"] = macd_indicator.macd().fillna(0.0)  # 默认值0.0
        df["macd_signal"] = macd_indicator.macd_signal().fillna(0.0)  # 默认值0.0
        df["macd_histogram"] = macd_indicator.macd_diff().fillna(0.0)  # 默认值0.0

        # 计算ADX和DI指标
        adx_indicator = ta.trend.ADXIndicator(
            high=df["high"], low=df["low"], close=df["close"], window=14
        )
        df["adx"] = adx_indicator.adx().fillna(25.0)  # 默认值25.0
        df["di_plus"] = adx_indicator.adx_pos().fillna(0.0)  # +DI指标
        df["di_minus"] = adx_indicator.adx_neg().fillna(0.0)  # -DI指标

        # 先移除未收盘的最后一根K线（如果存在）
        if not df.empty:
            kline_interval = pd.Timedelta(minutes=5)
            last_timestamp = df.iloc[-1]["timestamp"]
            now = pd.Timestamp.utcnow().replace(tzinfo=None)  # 让now为tz-naive
            if last_timestamp + kline_interval > now:
                df = df.iloc[:-1]
                logger.info(
                    f"Removed last unclosed candle at {last_timestamp} for symbol {symbol}"
                )
        matched_row_k_line_model: Optional[ProcessAIKlineModel] = None
        # 再截取最后 N 条数据
        df = self.enrich_trend_structure(df)
        df = self.add_multi_timeframe_emas(df)
        if trigger_timestamp:
            ts = pd.to_datetime(trigger_timestamp)
            matched_row = df[df["timestamp"] == ts].iloc[0]
            matched_row_k_line_model = ProcessAIKlineModel.model_validate(
                {
                    "timestamp": matched_row["timestamp"].strftime("%Y-%m-%d %H:%M:%S"),
                    "close": self.optimize_number(matched_row["close"]),
                    "rsi": self.optimize_number(matched_row["rsi"]),
                    "ma_short": self.optimize_number(matched_row["ma_short"]),
                    "ma_long": self.optimize_number(matched_row["ma_long"]),
                    "amplitude": round(matched_row["amplitude"], 5),
                    "volume": round(matched_row["volume"], 2),
                    "quote_volume": round(matched_row["quote_volume"], 2),
                    "high": self.optimize_number(matched_row["high"]),
                    "low": self.optimize_number(matched_row["low"]),
                    "macd": self.optimize_number(matched_row["macd"]),
                    "macd_signal": self.optimize_number(matched_row["macd_signal"]),
                    "macd_histogram": self.optimize_number(
                        matched_row["macd_histogram"]
                    ),
                    "open": self.optimize_number(matched_row["open"]),
                    "ema5": self.optimize_number(matched_row["ema5"]),
                    "ema9": self.optimize_number(matched_row["ema9"]),
                    "ema13": self.optimize_number(matched_row["ema13"]),
                    "ema21": self.optimize_number(matched_row["ema21"]),
                    "ema50": self.optimize_number(matched_row["ema50"]),
                    "ema100": self.optimize_number(matched_row["ema100"]),
                    "ema200": self.optimize_number(matched_row["ema200"]),
                    "ema21_slope": round(matched_row["ema21_slope"], 5),
                    "bb_breakout": matched_row["bb_breakout"],
                    "volume_trend": matched_row["volume_trend"],
                    "adx": self.optimize_number(matched_row["adx"]),
                    "di_plus": self.optimize_number(matched_row["di_plus"]),
                    "di_minus": self.optimize_number(matched_row["di_minus"]),
                    "ema21_15m": self.optimize_number(matched_row["ema21_15m"]),
                    "ema50_15m": self.optimize_number(matched_row["ema50_15m"]),
                    "ema21_1h": self.optimize_number(matched_row["ema21_1h"]),
                    "ema50_1h": self.optimize_number(matched_row["ema50_1h"]),
                }
            )
            logger.info(
                f"Matched row for trigger timestamp {trigger_timestamp}: {matched_row_k_line_model}"
            )

        df = df.tail(window_size).dropna()
        df = self.add_volume_profile_zones(df=df, bins=30)
        df = self.add_vwap(df)
        # 转换为结构化 JSON
        result: list[ProcessAIKlineModel] = []
        for _, row in df.iterrows():
            result.append(
                ProcessAIKlineModel.model_validate(
                    {
                        "timestamp": row["timestamp"].strftime("%Y-%m-%d %H:%M:%S"),
                        "close": self.optimize_number(row["close"]),
                        "rsi": self.optimize_number(row["rsi"]),
                        "ma_short": self.optimize_number(row["ma_short"]),
                        "ma_long": self.optimize_number(row["ma_long"]),
                        "amplitude": round(row["amplitude"], 5),
                        "volume": round(row["volume"], 2),
                        "quote_volume": round(row["quote_volume"], 2),
                        "high": self.optimize_number(row["high"]),
                        "low": self.optimize_number(row["low"]),
                        "macd": self.optimize_number(row["macd"]),
                        "macd_signal": self.optimize_number(row["macd_signal"]),
                        "macd_histogram": self.optimize_number(row["macd_histogram"]),
                        "open": self.optimize_number(row["open"]),
                        "ema5": self.optimize_number(row["ema5"]),
                        "ema9": self.optimize_number(row["ema9"]),
                        "ema13": self.optimize_number(row["ema13"]),
                        "ema21": self.optimize_number(row["ema21"]),
                        "ema50": self.optimize_number(row["ema50"]),
                        "ema100": self.optimize_number(row["ema100"]),
                        "ema200": self.optimize_number(row["ema200"]),
                        "ema21_slope": round(row["ema21_slope"], 5),
                        "bb_breakout": row["bb_breakout"],
                        "volume_trend": row["volume_trend"],
                        "adx": self.optimize_number(row["adx"]),
                        "di_plus": self.optimize_number(row["di_plus"]),
                        "di_minus": self.optimize_number(row["di_minus"]),
                        "ema21_15m": self.optimize_number(row["ema21_15m"]),
                        "ema50_15m": self.optimize_number(row["ema50_15m"]),
                        "ema21_1h": self.optimize_number(row["ema21_1h"]),
                        "ema50_1h": self.optimize_number(row["ema50_1h"]),
                    }
                )
            )
        vwap_value = df["vwap"].iloc[-1] if "vwap" in df.columns else None
        vp_zone_1 = (
            df["volume_profile_zone_1"].iloc[-1]
            if "volume_profile_zone_1" in df.columns
            else None
        )
        vp_zone_2 = (
            df["volume_profile_zone_2"].iloc[-1]
            if "volume_profile_zone_2" in df.columns
            else None
        )
        try:
            current_funding_rate = self.get_funding_rate(symbol=symbol)
        except Exception as e:
            logger.error(f"Error fetching funding rate: {e}")
            current_funding_rate = None
        try:
            funding_rate_history = self.get_funding_rate_history(symbol=symbol)
        except Exception as e:
            logger.error(f"Error fetching funding rate history: {e}")
            funding_rate_history = []
        max_high = df["high"].max() if not df.empty else None
        min_low = df["low"].min() if not df.empty else None
        return ProcessAIKlineResponse(
            data=result,
            symbol=candles.symbol,
            request_time=datetime.now().isoformat(timespec="minutes"),
            count=len(result),
            latest_price=latest_price,
            vwap=vwap_value,
            volume_profiles=[vp_zone_1, vp_zone_2],
            current_funding_rate=current_funding_rate,
            history_funding_rates=funding_rate_history,
            # trigger_row=matched_row_k_line_model,
            # trigger_signal=trigger_signal,
            max_high=max_high,
            min_low=min_low,
        )

    def get_futures_account_information(self) -> FuturesAccountInformation | None:
        """
        curl "https://api.bitget.com/api/v2/mix/account/accounts?productType=USDT-FUTURES"
        """
        try:
            request_path = "/api/v2/mix/account/accounts"
            url = f"{self.base_bitget_url}{request_path}"

            response = self.request_with_retry(
                method="GET",
                url=url,
                params={
                    "productType": "USDT-FUTURES",
                },
            )
            for item in response:
                if item["marginCoin"] == "USDT":
                    return FuturesAccountInformation(**item)
            return None
        except Exception as e:
            logger.error(f"Error fetching futures account information: {e}")
            return None

    def get_spot_account_assets(self, coin: str = "USDT") -> SpotAssetsModel | None:
        """
        curl "https://api.bitget.com/api/v2/spot/account/assets?coin=USDT"
        """
        try:
            request_path = "/api/v2/spot/account/assets"
            url = f"{self.base_bitget_url}{request_path}"

            response = self.request_with_retry(
                method="GET",
                url=url,
                params={
                    "coin": coin,
                },
            )
            return SpotAssetsModel(**response[0])
        except Exception as e:
            logger.error(f"Error fetching spot account assets: {e}")
            return None

    def get_all_spot_account_assets(self) -> list[SpotAssetsModel]:
        """
        curl "https://api.bitget.com/api/v2/spot/account/assets?coin=USDT"
        """
        try:
            request_path = "/api/v2/spot/account/assets"
            url = f"{self.base_bitget_url}{request_path}"

            response = self.request_with_retry(
                method="GET",
                url=url,
                params={},
            )
            return [SpotAssetsModel(**item) for item in response]
        except Exception as e:
            logger.error(f"Error fetching spot account assets: {e}")
            return []

    def get_all_current_spot_orders(
        self, tokens: list[str], page_size: int = 30
    ) -> dict[str, list[SpotTradeOrderModel]]:
        """
        spot/v1/trace/order/orderCurrentList
        """
        id_greater_than = None
        fetch_times = 1
        request_path = "/api/v2/copy/spot-trader/order-current-track"
        url = f"{self.base_bitget_url}{request_path}"
        orders = self.request_with_retry(
            method="GET",
            url=url,
            params={"limit": page_size},
        )
        result_list = orders["trackingList"]
        spot_orders = []
        if result_list:
            spot_orders = [SpotTradeOrderModel(**data) for data in result_list]
            while len(result_list) == page_size:
                fetch_times += 1
                id_greater_than = result_list["endId"]
                logger.info(
                    f"Fetching more orders with id_greater_than {id_greater_than}"
                )
                orders = self.request_with_retry(
                    method="POST",
                    url=url,
                    params={"limit": page_size, "idGreaterThan": id_greater_than},
                )
                result_list = orders["trackingList"]
                if result_list:
                    spot_orders.extend(
                        [SpotTradeOrderModel(**data) for data in result_list]
                    )
        logger.info(
            f"Successfully fetched {len(spot_orders)} spot orders and {fetch_times=}"
        )
        filtered_orders: dict[str, list[SpotTradeOrderModel]] = {}
        for token in tokens:
            if token not in filtered_orders:
                filtered_orders[token] = []
            for order in spot_orders:
                if token.upper() == "X":
                    if order.symbol == f"{token.upper()}NEWUSDT":
                        filtered_orders[token].append(order)
                    elif order.symbol == f"{token.upper()}USDT":
                        filtered_orders[token].append(order)
                elif order.symbol == f"{token.upper()}USDT":
                    filtered_orders[token].append(order)
        return filtered_orders

    def modify_order_for_spot(
        self,
        track_no: str,
        stop_loss: float | None = None,
        stop_win: float | None = None,
    ) -> bool:
        """
        v2/copy/spot-trader/order-modify-tpsl
        """
        try:
            request_path = "/api/v2/copy/spot-trader/order-modify-tpsl"
            url = f"{self.base_bitget_url}{request_path}"
            params = {"trackNo": track_no}
            if stop_loss:
                params["stopLossPrice"] = self.optimize_number(stop_loss)
            if stop_win:
                params["stopSurplusPrice"] = self.optimize_number(stop_win)
            response = self.request_with_retry(
                method="POST",
                url=url,
                params=params,
            )
        except Exception as e:
            raise ValueError(
                f"Error modifying order: {e} with {track_no=} and {stop_loss=} and {self.optimize_number(stop_loss)}"
            )
        response_code = response.get("code")
        if response_code == "00000":
            return True
        else:
            return False

    def get_current_futures_track_list(self, symbol: str) -> list[TrackingItem]:
        """
        https://api.bitget.com/api/v2/copy/mix-trader/order-current-track?symbol=BTCUSDT&productType=usdt-futures&limit=20
        """
        page_size = 50
        current_orders = []
        request_path = "/api/v2/copy/mix-trader/order-current-track"
        url = f"{self.base_bitget_url}{request_path}"
        symbol = symbol.upper()
        if "USDT" not in symbol:
            symbol = f"{symbol}USDT"
        response = self.request_with_retry(
            method="GET",
            url=url,
            params={
                "productType": "USDT-FUTURES",
                "limit": page_size,
                "symbol": symbol,
            },
        )
        logger.info(f"Response from {url}: {response}")
        trader_current_track = TrackingList(**response)
        if trader_current_track.trackingList:
            current_orders.extend(trader_current_track.trackingList)
        if not trader_current_track.trackingList:
            return current_orders
        while len(trader_current_track.trackingList) == page_size:
            response = self.request_with_retry(
                method="POST",
                url=url,
                params={
                    "productType": "USDT-FUTURES",
                    "limit": page_size,
                    "idLessThan": trader_current_track.endId,
                    "symbol": symbol,
                },
            )
            trader_current_track = TrackingList(**response)
            if trader_current_track.trackingList:
                current_orders.extend(trader_current_track.trackingList)

        logger.info(f"Successfully retrieved {len(current_orders)} orders")
        return current_orders

    def get_current_futures_open_positions(
        self, symbol: str | None = None
    ) -> list[PositionInfo]:
        """
        /api/v2/mix/position/all-position
        """
        if symbol:
            symbol = symbol.upper()
            if "USDT" not in symbol:
                symbol = f"{symbol}USDT"
        response = self.request_with_retry(
            method="GET",
            url=f"{self.base_bitget_url}/api/v2/mix/position/all-position",
            params={"productType": "USDT-FUTURES"},
        )
        if symbol:
            positions = (
                [item for item in response if item["symbol"] == symbol]
                if symbol
                else response
            )
            return [PositionInfo(**item) for item in positions]
        else:
            return [PositionInfo(**item) for item in response]

    def optimize_number(self, num: float) -> float:
        # 处理NaN值
        if pd.isna(num):
            return 0.0

        if num >= 10:
            if num >= 10000:
                return float(f"{int(num)}")
            if num >= 100:
                return float(f"{num:.1f}")  # 保留一位小数
            # 大于等于1的数，保留两位小数，并返回字符串
            return float(f"{num:.2f}")

        elif num < 0.01:
            # 小于0.01的数，保留小数部分第一个非零数及其后一位，并返回字符串
            str_num = f"{num:.10f}".lstrip("0")  # 将小数转为字符串，去掉前导0
            first_non_zero = str_num.find(".") + 1
            while first_non_zero < len(str_num) and str_num[first_non_zero] == "0":
                first_non_zero += 1
            return float(str_num[: first_non_zero + 4])  # 保留到第一个非零数后4位
        elif num > 0.5:
            return float(f"{num:.3f}")
        elif num > 0.1 or num > 0.05:
            return float(f"{num:.4f}")
        elif num > 0.01:
            return float(f"{num:.5f}")
        else:
            # 小于1的数，保留小数部分第一个非零数及其后一位，并返回字符串
            str_num = f"{num:.10f}".lstrip("0")  # 将小数转为字符串，去掉前导0
            first_non_zero = str_num.find(".") + 1
            while first_non_zero < len(str_num) and str_num[first_non_zero] == "0":
                first_non_zero += 1
            return float(str_num[: first_non_zero + 3])  # 保留到第一个非零数后三位

    def get_funding_rate_history(
        self, symbol: str, limit: int = 5
    ) -> list[FundingRateHistoryModel]:
        """curl "https://api.bitget.com/api/v2/mix/market/history-fund-rate?symbol=BTCUSDT&productType=usdt-futures
        limit max 100
        """
        symbol = symbol.upper()
        if "USDT" not in symbol:
            symbol = f"{symbol}USDT"
        try:
            request_path = "/api/v2/mix/market/history-fund-rate"
            url = f"{self.base_bitget_url}{request_path}"
            params = {
                "symbol": symbol,
                "productType": "usdt-futures",
                "pageSize": limit,
            }
            response = self.request_with_retry(
                method="GET",
                url=url,
                params=params,
            )
        except Exception as e:
            raise ValueError(f"Error fetching funding rate: {e}")
        return [FundingRateHistoryModel(**item) for item in response]

    def get_funding_rate(self, symbol: str) -> FundingRateModel:
        """curl "https://api.bitget.com/api/v2/mix/market/current-fund-rate?symbol=BTCUSDT&productType=usdt-futures"""
        symbol = symbol.upper()
        if "USDT" not in symbol:
            symbol = f"{symbol}USDT"
        try:
            request_path = "/api/v2/mix/market/current-fund-rate"
            url = f"{self.base_bitget_url}{request_path}"
            params = {"symbol": symbol, "productType": "usdt-futures"}
            response = self.request_with_retry(
                method="GET",
                url=url,
                params=params,
            )
            return FundingRateModel(**response[0])
        except Exception as e:
            raise ValueError(f"Error fetching funding rate: {e}")

    def get_order_fill_history(
        self,
        symbol: str,
        limit: int = 100,
        weeks: int = 1,
    ) -> list[FuturesFillOrderHistoryModel]:
        """
        GET /api/v2/mix/order/fill-history
        get order fill history for weeks
        """
        symbol = symbol.upper()
        if "USDT" not in symbol:
            symbol = f"{symbol}USDT"
        futures_fill_order_histories: list[FuturesFillOrderHistoryModel] = []

        try:
            request_path = "/api/v2/mix/order/fill-history"
            url = f"{self.base_bitget_url}{request_path}"

            # 按周搜索，每周分别查询
            for week in range(weeks):
                # 计算每周的开始时间
                # week=0: 前1周 (7天前)
                # week=1: 前2周 (14天前)
                # week=2: 前3周 (21天前)
                start_days_ago = (week + 1) * 7
                start_time_datetime = datetime.now() - timedelta(days=start_days_ago)
                start_time = int(start_time_datetime.timestamp() * 1000)

                logger.info(
                    f"Fetching week {week + 1} data, starting {start_days_ago} days ago at {start_time_datetime}"
                )

                params = {
                    "symbol": symbol,
                    "productType": "usdt-futures",
                    "limit": limit,
                    "startTime": start_time,
                }

                # 获取该周的第一页数据
                response = self.request_with_retry(
                    method="GET",
                    url=url,
                    params=params,
                )
                futures_fill_list_model = FuturesFillListModel(**response)
                weekly_histories = futures_fill_list_model.fillList

                # 分页获取该周的所有数据
                while len(futures_fill_list_model.fillList) == limit:
                    params["endId"] = futures_fill_list_model.endId
                    response = self.request_with_retry(
                        method="GET",
                        url=url,
                        params=params,
                    )
                    futures_fill_list_model = FuturesFillListModel(**response)
                    weekly_histories.extend(futures_fill_list_model.fillList)

                logger.info(
                    f"Week {week + 1}: Fetched {len(weekly_histories)} fill order histories"
                )
                futures_fill_order_histories.extend(weekly_histories)

                # 重置endId参数，为下一周的查询做准备
                params.pop("endId", None)

            logger.info(
                f"Total fetched fill order histories for {weeks} weeks: {len(futures_fill_order_histories)}"
            )
            return futures_fill_order_histories
        except Exception as e:
            raise ValueError(f"Error fetching order fill history: {e}")

    def get_coin_info(self, symbol: str | None = None) -> list[CoinBaseInformation]:
        """
        GET /api/v2/spot/public/symbols
        获取币种信息
        """
        url = f"{self.base_bitget_url}/api/v2/spot/public/symbols"
        if symbol:
            symbol = symbol.upper()
            if "USDT" not in symbol:
                symbol = f"{symbol}USDT"
            params = {"symbol": symbol}
        else:
            params = {}
        response = self.request_with_retry_base_response(
            method="GET",
            url=url,
            params=params,
        )
        if not response.data:
            raise ValueError(f"No coin information found for {symbol}")
        return [CoinBaseInformation(**item) for item in response.data]

    def place_spot_order(
        self,
        symbol: str,
        side: Literal["buy", "sell"],
        usdt_base_amount: float | None = None,
        coin_base_amount: float | None = None,
        order_type: Literal["limit", "market"] = "market",
    ) -> PlaceSpotOrderResponse:
        """
        POST /api/v2/spot/trade/place-order
        """
        symbol = symbol.upper()
        if "USDT" not in symbol:
            symbol = f"{symbol}USDT"
        url = f"{self.base_bitget_url}/api/v2/spot/trade/place-order"
        if side == "buy":
            size = usdt_base_amount
            logger.info(f"Placing {side} order for {size} USDT at {order_type} price")
        else:
            logger.info(
                f"Placing {side} order for {coin_base_amount} {symbol} at {order_type} price"
            )
            coin_info = self.get_coin_info(symbol=symbol)[0]
            size = coin_base_amount
            # 需要直接truncate到小数点后coin_info.quantity_precision位
            truncate_size = Decimal(str(size)).quantize(
                Decimal("1e-{}".format(coin_info.quantity_precision)),
                rounding=ROUND_DOWN,
            )
            size = float(truncate_size)
            logger.info(
                f"Rounding size to {size} for {symbol} with precision {coin_info.quantity_precision}"
            )
        if size is None:
            raise ValueError(
                "Either usdt_base_amount or coin_base_amount must be provided"
            )
        body = {
            "symbol": symbol,
            "side": side,
            "orderType": order_type,
            "size": size,
        }
        response = self.request_with_retry_base_response(
            method="POST", url=url, params=body
        )
        if not response:
            raise ValueError("No response from Bitget API")
        place_spot_order_response = PlaceSpotOrderResponse.model_validate(response.data)
        return place_spot_order_response

    def get_futures_contracts_info(
        self, symbol: str | None = None
    ) -> list[FuturesContractInformation]:
        """
        GET /api/v2/mix/market/contracts
        获取期货合约信息
        """
        url = f"{self.base_bitget_url}/api/v2/mix/market/contracts"
        if symbol:
            symbol = symbol.upper()
            if "USDT" not in symbol:
                symbol = f"{symbol}USDT"
            params = {"symbol": symbol, "productType": "USDT-FUTURES"}
        else:
            params = {}
        response = self.request_with_retry_base_response(
            method="GET",
            url=url,
            params=params,
        )
        if not response.data:
            raise ValueError(f"No contract information found for {symbol}")
        return [FuturesContractInformation(**item) for item in response.data]

    def place_futures_order(
        self,
        symbol: str,
        trade_side: Literal["open", "close"],
        side: Literal["buy", "sell"],
        size: float | None = None,
        order_type: Literal["limit", "market"] = "market",
        usdt_base_amount: float | None = None,
        leverage: int = 5,
        current_price: float | None = None,
    ) -> list[PositionInfo]:
        """
        POST /api/v2/mix/order/place-order
        """
        if current_price is None:
            candle_resp = self.get_futures_candle(symbol=symbol, window_size=1)
            if not candle_resp.data:
                raise ValueError(
                    f"No candle data returned for {symbol}, cannot determine current price"
                )
            current_price = float(candle_resp.data[0].close)
        if usdt_base_amount:
            size = usdt_base_amount * leverage / current_price
            logger.info(
                f"Calculated size {size} from usdt_base_amount {usdt_base_amount} and current_price {current_price}"
            )

        logger.info(f"Placing {side} order for {size} {symbol} at {order_type} price")
        coin_info = self.get_futures_contracts_info(symbol=symbol)[0]
        # 需要直接truncate到小数点后coin_info.volume_place位
        if size < coin_info.min_trade_num:
            logger.warning(
                f"Size {size} is less than minimum trade size {coin_info.min_trade_num} for {symbol}"
            )
            size = coin_info.min_trade_num
        size = self.truncate(size, coin_info.volume_place)
        logger.info(
            f"Rounding size to {size} for {symbol} with precision {coin_info.volume_place}"
        )
        url = f"{self.base_bitget_url}/api/v2/mix/order/place-order"
        body = {
            "symbol": symbol,
            "productType": "USDT-FUTURES",
            "marginCoin": "USDT",
            "marginMode": "isolated",
            "side": side,
            "size": size,
            "orderType": order_type,
            "tradeSide": trade_side,
        }
        if order_type == "limit" and current_price is not None:
            # Truncate price to exchange precision (e.g. BTC=1, SOL=2, PEPE=6)
            price_precision = int(getattr(coin_info, "price_place", 2))
            body["price"] = str(self.truncate(current_price, price_precision))
            body["force"] = "gtc"  # Good Till Cancel
        response = self.request_with_retry_base_response(
            method="POST", url=url, params=body
        )
        if not response:
            raise ValueError("No response from Bitget API")
        # Extract orderId from response data for limit order tracking
        order_id = ""
        if hasattr(response, "data") and isinstance(response.data, dict):
            order_id = response.data.get("orderId", "")
        if order_id and order_type == "limit":
            logger.info(f"Limit order placed: {symbol} orderId={order_id}")
        # Store last order_id for limit order tracking
        self._last_order_id = order_id
        exist_positions = self.get_current_futures_open_positions(symbol=symbol)
        return exist_positions

    def cancel_futures_order(self, symbol: str, order_id: str) -> bool:
        """Cancel a pending futures order. Returns True if successful."""
        url = f"{self.base_bitget_url}/api/v2/mix/order/cancel-order"
        body = {
            "symbol": symbol,
            "productType": "USDT-FUTURES",
            "orderId": order_id,
        }
        try:
            self.request_with_retry_base_response(method="POST", url=url, params=body)
            logger.info(f"Cancelled order {order_id} for {symbol}")
            return True
        except Exception as e:
            logger.warning(f"Failed to cancel order {order_id} for {symbol}: {e}")
            return False

    def get_open_orders(self, symbol: str) -> list[dict]:
        """Get pending (unfilled) orders for a symbol."""
        url = f"{self.base_bitget_url}/api/v2/mix/order/orders-pending"
        params = {
            "symbol": symbol,
            "productType": "USDT-FUTURES",
        }
        try:
            response = self.request_with_retry_base_response(
                method="GET", url=url, params=params
            )
            if response and hasattr(response, "data"):
                data = response.data
                if isinstance(data, dict):
                    return data.get("entrustedList") or []
                if isinstance(data, list):
                    return data
            return []
        except Exception:
            return []

    def truncate(self, value: float, decimals: int) -> float:
        factor = 10**decimals
        return math.floor(value * factor) / factor

    def close_positions(
        self, symbol: str, hold_side: Literal["long", "short"]
    ) -> BaseBitgetResponse:
        """
        POST /api/v2/mix/order/close-positions
        """
        url = f"{self.base_bitget_url}/api/v2/mix/order/close-positions"
        body = {
            "symbol": symbol,
            "holdSide": hold_side,
            "productType": "USDT-FUTURES",
        }
        response = self.request_with_retry_base_response(
            method="POST", url=url, params=body
        )
        if not response:
            raise ValueError("No response from Bitget API")
        return response

    def set_pos_tp_sl(
        self,
        symbol: str,
        hold_side: Literal["long", "short"],
        trigger_price: float,
        plan_type: Literal["pos_profit", "pos_loss"],
        provided_price: float | None = None,
    ) -> SetTPSLResponse:
        """
        POST /api/v2/mix/order/place-tpsl-order
        设置持仓止盈或止损订单
        """
        url = f"{self.base_bitget_url}/api/v2/mix/order/place-tpsl-order"
        # 获取最新价格
        if provided_price:
            current_price = float(
                self.get_futures_candle(symbol=symbol, window_size=1).data[0].close
            )
            logger.info(
                f"Adjusting trigger price from {trigger_price} to account for price change from {provided_price} to {current_price}"
            )
            # 计算latest_price 和 current_price的差值
            price_difference = current_price - provided_price
            # 然后反馈给trigger_price
            trigger_price = trigger_price + price_difference
            logger.info(f"New trigger price is {trigger_price}")

        trigger_price = self.optimize_number(trigger_price)
        logger.info(
            f"Setting {plan_type} order for {hold_side} position on {symbol} at trigger price {trigger_price}"
        )
        body = {
            "symbol": symbol,
            "productType": "USDT-FUTURES",
            "marginCoin": "USDT",
            "holdSide": hold_side,
            "triggerPrice": trigger_price,
            "planType": plan_type,
        }
        response = self.request_with_retry_base_response(
            method="POST", url=url, params=body
        )
        if not response:
            raise ValueError("No response from Bitget API")
        return SetTPSLResponse(
            **response.model_dump(),
            trigger_price=trigger_price,
        )

    def set_leverage(
        self, symbol: str, leverage: int, margin_mode: str = "isolated"
    ) -> BaseBitgetResponse:
        """
        设定杠杆倍数
        参考文档: https://bitgetlimited.github.io/apidoc/en/mix/#set-leverage
        例如: set_leverage("BTCUSDT", 10)
        POST /api/v2/mix/account/set-leverage
        """
        url = f"{self.base_bitget_url}/api/v2/mix/account/set-leverage"
        body = {
            "symbol": symbol,
            "productType": "USDT-FUTURES",
            "marginCoin": "USDT",
        }
        if margin_mode == "isolated":

            body["longLeverage"] = leverage
            body["shortLeverage"] = leverage
            logger.info(
                f"Setting isolated leverage to {leverage}x for both long and short"
            )
        else:
            body["leverage"] = leverage
            logger.info(f"Setting cross leverage to {leverage}x")
        response = self.request_with_retry_base_response(
            method="POST", url=url, params=body
        )
        if not response:
            raise ValueError("No response from Bitget API")
        logger.info(f"Set leverage response: {response}")
        return response

    def set_margin_mode(
        self, symbol: str, margin_mode: Literal["isolated", "crossed"] = "isolated"
    ) -> BaseBitgetResponse:
        """
        设定保证金模式
        参考文档: https://bitgetlimited.github.io/apidoc/en/mix/#set-margin-mode
        例如: set_margin_mode("BTCUSDT", "isolated")
        POST /api/v2/mix/account/set-margin-mode
        """
        url = f"{self.base_bitget_url}/api/v2/mix/account/set-margin-mode"
        body = {
            "symbol": symbol,
            "productType": "USDT-FUTURES",
            "marginCoin": "USDT",
            "marginMode": margin_mode.upper(),  # ISOLATED or CROSSED
        }
        response = self.request_with_retry_base_response(
            method="POST", url=url, params=body
        )
        if not response:
            raise ValueError("No response from Bitget API")
        logger.info(f"Set margin mode response: {response}")
        return response

    def get_history_contract_positions(
        self, symbol: str
    ) -> list[HistoryContractPositionsModel]:
        """
        GET /api/v2/mix/position/history-position
        """
        symbol = symbol.upper()
        if "USDT" not in symbol:
            symbol = f"{symbol}USDT"
        url = f"{self.base_bitget_url}/api/v2/mix/position/history-position"
        response = self.request_with_retry_base_response(
            method="GET",
            url=url,
            params={"symbol": symbol, "productType": "USDT-FUTURES", "limit": 10},
        )
        if not response:
            raise ValueError("No response from Bitget API")
        return [
            HistoryContractPositionsModel(**item)
            for item in response.data.get("list", [])
        ]

    def get_all_contracts_tickers(self) -> list[ContractTickerModel]:
        """
        GET /api/v2/mix/market/tickers
        获取所有合约的最新行情
        """
        url = f"{self.base_bitget_url}/api/v2/mix/market/tickers"
        response = self.request_with_retry_base_response(
            method="GET",
            url=url,
            params={"productType": "USDT-FUTURES"},
        )
        if not response:
            raise ValueError("No response from Bitget API")
        return [ContractTickerModel(**item) for item in response.data]

    def get_filtered_contracts_tickers(
        self,
        min_usdt_volume: float = 5000000,
        min_volatility: float = 0.02,  # 最小波动率2%
        max_spread_ratio: float = 0.001,  # 最大价差比例0.1%
        max_funding_rate: float = 0.01,  # 最大资金费率1%
        min_holding_amount: float = 1000000,  # 最小持仓量100万USDT
        sort_by_volatility: bool = True,  # 是否按波动率排序
        limit: int = 50,  # 返回币对数量限制
        exclude_symbols: list[str] = [],
    ) -> list[ContractTickerModel]:
        """
        多层筛选获取合约最新行情

        筛选层级：
        1. USDT成交量筛选
        2. 价格筛选（过滤低价币，mark_price < 0.01）
        3. 波动幅度筛选
        4. 价差流动性筛选
        5. 资金费率风险筛选
        6. 持仓量活跃度筛选
        7. 按波动率排序并限制数量
        """
        all_tickers = self.get_all_contracts_tickers()

        # 第一层：USDT成交量筛选
        filtered_tickers = [
            ticker
            for ticker in all_tickers
            if ticker.usdt_volume and ticker.usdt_volume >= min_usdt_volume
        ]
        logger.info(
            f"第一层筛选后：{len(filtered_tickers)} 个币对（USDT成交量 >= {min_usdt_volume/1000000:.1f}M）"
        )

        # 第二层：价格筛选（过滤低价币）
        price_filtered = [
            ticker
            for ticker in filtered_tickers
            if ticker.mark_price and ticker.mark_price >= 0.01
        ]
        logger.info(f"第二层筛选后：{len(price_filtered)} 个币对（标记价格 >= 0.01）")

        # 第三层：波动幅度筛选
        volatility_filtered: list[ContractTickerModel] = []
        for ticker in price_filtered:
            if ticker.high_24h and ticker.low_24h and ticker.last_pr:
                # 计算24小时波动率
                volatility = (ticker.high_24h - ticker.low_24h) / ticker.last_pr
                if volatility >= min_volatility:
                    # 为后续排序添加波动率属性
                    ticker.volatility = volatility
                    volatility_filtered.append(ticker)
        logger.info(
            f"第三层筛选后：{len(volatility_filtered)} 个币对（波动率 >= {min_volatility*100:.1f}%）"
        )

        # 第四层：价差流动性筛选
        spread_filtered: list[ContractTickerModel] = []
        for ticker in volatility_filtered:
            if (
                ticker.ask_pr
                and ticker.bid_pr
                and ticker.ask_pr > 0
                and ticker.bid_pr > 0
            ):
                # 计算价差比例
                spread_ratio = (ticker.ask_pr - ticker.bid_pr) / ticker.last_pr
                if spread_ratio <= max_spread_ratio:
                    ticker.spread_ratio = spread_ratio
                    spread_filtered.append(ticker)
        logger.info(
            f"第四层筛选后：{len(spread_filtered)} 个币对（价差比例 <= {max_spread_ratio*100:.3f}%）"
        )

        # 第五层：资金费率筛选
        funding_filtered: list[ContractTickerModel] = []
        for ticker in spread_filtered:
            if ticker.funding_rate is not None:
                # 过滤掉极端资金费率（绝对值）
                if abs(ticker.funding_rate) <= max_funding_rate:
                    funding_filtered.append(ticker)
        logger.info(
            f"第五层筛选后：{len(funding_filtered)} 个币对（资金费率绝对值 <= {max_funding_rate*100:.2f}%）"
        )

        # 第六层：持仓量筛选
        holding_filtered: list[ContractTickerModel] = []
        for ticker in funding_filtered:
            if ticker.holding_amount and ticker.holding_amount >= min_holding_amount:
                holding_filtered.append(ticker)
        logger.info(
            f"第六层筛选后：{len(holding_filtered)} 个币对（持仓量 >= {min_holding_amount/1000000:.1f}M USDT）"
        )

        # 第七层：按波动率排序并限制数量
        if sort_by_volatility:
            holding_filtered.sort(
                key=lambda x: getattr(x, "volatility", 0), reverse=True
            )
        # remove excluded symbols first
        final_tickers = [
            ticker
            for ticker in holding_filtered
            if ticker.symbol not in exclude_symbols
        ][:limit]
        logger.info(f"最终筛选结果：{len(final_tickers)} 个币对")

        return final_tickers

    def get_contracts_filtering_stats(
        self, tickers: list[ContractTickerModel]
    ) -> dict[str, Any]:
        """
        获取筛选后币对的统计信息
        """
        if not tickers:
            return {}

        stats = {
            "count": len(tickers),
            "symbols": [ticker.symbol for ticker in tickers],
            "avg_usdt_volume": sum(ticker.usdt_volume or 0 for ticker in tickers)
            / len(tickers),
            "avg_volatility": sum(
                getattr(ticker, "volatility", 0) or 0 for ticker in tickers
            )
            / len(tickers),
            "avg_funding_rate": sum(ticker.funding_rate or 0 for ticker in tickers)
            / len(tickers),
            "avg_holding_amount": sum(ticker.holding_amount or 0 for ticker in tickers)
            / len(tickers),
            "top_10_by_volatility": [
                {
                    "symbol": ticker.symbol,
                    "volatility": f"{(getattr(ticker, 'volatility', 0) or 0) * 100:.2f}%",
                    "usdt_volume": f"{(ticker.usdt_volume or 0) / 1000000:.1f}M",
                    "funding_rate": f"{(ticker.funding_rate or 0) * 100:.3f}%",
                    "holding_amount": f"{(ticker.holding_amount or 0) / 1000000:.1f}M",
                }
                for ticker in sorted(
                    tickers,
                    key=lambda x: getattr(x, "volatility", 0) or 0,
                    reverse=True,
                )[:10]
            ],
        }
        return stats

    def get_spot_order_book(
        self, symbol: str, limit: int = 150, type: str = "step0"
    ) -> SpotOrderBookModel:
        """
        GET /api/v2/spot/market/orderbook
        获取现货订单簿
        """
        symbol = symbol.upper()
        if "USDT" not in symbol:
            symbol = f"{symbol}USDT"
        url = f"{self.base_bitget_url}/api/v2/spot/market/orderbook"
        response = self.request_with_retry_base_response(
            method="GET",
            url=url,
            params={"symbol": symbol, "limit": limit, "type": type},
        )
        if not response:
            raise ValueError("No response from Bitget API")
        return SpotOrderBookModel(**response.data, symbol=symbol)

    def get_spot_market_fills(
        self, symbol: str, limit: int = 500
    ) -> list[MarketFillModel]:
        """
        GET /api/v2/spot/market/fills
        获取现货市场成交记录
        """
        symbol = symbol.upper()
        if "USDT" not in symbol:
            symbol = f"{symbol}USDT"
        url = f"{self.base_bitget_url}/api/v2/spot/market/fills"
        response = self.request_with_retry_base_response(
            method="GET",
            url=url,
            params={"symbol": symbol, "limit": limit},
        )
        if not response:
            raise ValueError("No response from Bitget API")
        return [MarketFillModel(**item) for item in response.data]

    def get_spot_market_merge_depth(
        self, symbol: str, precision: str = "scale1", limit: int = 100
    ) -> MarketMergeDepthModel:
        """
        GET /api/v2/spot/market/merge-depth
        获取现货市场合并深度数据
        """
        symbol = symbol.upper()
        if "USDT" not in symbol:
            symbol = f"{symbol}USDT"
        url = f"{self.base_bitget_url}/api/v2/spot/market/merge-depth"
        response = self.request_with_retry_base_response(
            method="GET",
            url=url,
            params={"symbol": symbol, "precision": precision, "limit": limit},
        )
        if not response:
            raise ValueError("No response from Bitget API")
        asks_depth = [
            PriceDepthModel(price=float(item[0]), size=float(item[1]))
            for item in response.data.get("asks", [])
        ]
        bids_depth = [
            PriceDepthModel(price=float(item[0]), size=float(item[1]))
            for item in response.data.get("bids", [])
        ]
        return MarketMergeDepthModel(
            precision=response.data.get("precision", ""),
            symbol=symbol,
            asks=asks_depth,
            bids=bids_depth,
            scale=response.data.get("scale", 0),
            isMaxPrecision=response.data.get("isMaxPrecision", False),
            ts=response.data.get("ts", 0),
        )

    def get_contract_merge_depth(
        self, symbol: str, precision: str = "scale1", limit: int = 100
    ) -> MarketMergeDepthModel:
        """
        GET /api/v2/mix/market/merge-depth
        获取合约市场合并深度数据
        """
        symbol = symbol.upper()
        if "USDT" not in symbol:
            symbol = f"{symbol}USDT"
        url = f"{self.base_bitget_url}/api/v2/mix/market/merge-depth"
        response = self.request_with_retry_base_response(
            method="GET",
            url=url,
            params={
                "symbol": symbol,
                "productType": "USDT-FUTURES",
                "precision": precision,
                "limit": limit,
            },
        )
        if not response:
            raise ValueError("No response from Bitget API")
        asks_depth = [
            PriceDepthModel(price=float(item[0]), size=float(item[1]))
            for item in response.data.get("asks", [])
        ]
        bids_depth = [
            PriceDepthModel(price=float(item[0]), size=float(item[1]))
            for item in response.data.get("bids", [])
        ]
        return MarketMergeDepthModel(
            precision=response.data.get("precision", ""),
            symbol=symbol,
            asks=asks_depth,
            bids=bids_depth,
            scale=response.data.get("scale", 0),
            isMaxPrecision=response.data.get("isMaxPrecision", False),
            ts=response.data.get("ts", 0),
        )

    def get_contract_market_fills(
        self, symbol: str, limit: int = 500
    ) -> list[MarketFillModel]:
        """
        GET /api/v2/mix/market/fills
        获取合约市场成交记录
        """
        symbol = symbol.upper()
        if "USDT" not in symbol:
            symbol = f"{symbol}USDT"
        url = f"{self.base_bitget_url}/api/v2/mix/market/fills"
        response = self.request_with_retry_base_response(
            method="GET",
            url=url,
            params={"symbol": symbol, "productType": "USDT-FUTURES", "limit": limit},
        )
        if not response:
            raise ValueError("No response from Bitget API")
        return [MarketFillModel(**item) for item in response.data]
