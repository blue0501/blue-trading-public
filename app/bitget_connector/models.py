from pydantic import BaseModel, Field, ConfigDict, model_validator
from typing import Optional, Any
from datetime import datetime, timezone
from collections import deque

import pytz


class CandlesRequestModel(BaseModel):
    symbol: str = Field(description="产品ID")
    period: str = Field(description="K线的时间单位,粒度（取值参考如下列表)")
    after: Optional[str] = Field(default="", description="ms,返回大于等于本时间之后的")
    before: Optional[str] = Field(default="", description="ms,返回小于等于本时间之前的")
    limit: Optional[str] = Field(
        default="100", description="查询条数 默认100，最大1000"
    )
    model_config = ConfigDict(populate_by_name=True)


class CandlesResponseModel(BaseModel):
    ts: str = Field(description="系统时间戳")
    open: str = Field(description="开盘价格")
    high: str = Field(description="最高价格")
    low: str = Field(description="最低价格")
    close: str = Field(description="收盘价格")
    base_vol: str = Field(description="交易币成交量")
    quote_vol: str = Field(description="计价币成交量")
    usdt_vol: str = Field(description="usdt成交量")


class SymbolResponseV2Model(BaseModel):
    symbol: str
    base_coin: str = Field(alias="baseCoin")
    quote_coin: str = Field(alias="quoteCoin")
    min_trade_amount: str = Field(alias="minTradeAmount")
    max_trade_amount: str = Field(alias="maxTradeAmount")
    taker_fee_rate: str = Field(alias="takerFeeRate")
    maker_fee_rate: str = Field(alias="makerFeeRate")
    price_precision: str = Field(alias="pricePrecision")
    quantity_precision: str = Field(alias="quantityPrecision")
    quote_precision: str = Field(alias="quotePrecision")
    min_trade_usdt: str = Field(alias="minTradeUSDT")
    status: str
    buy_limit_price_ratio: str = Field(alias="buyLimitPriceRatio")
    sell_limit_price_ratio: str = Field(alias="sellLimitPriceRatio")
    model_config = ConfigDict(populate_by_name=False)


class SymbolResponseModel(BaseModel):
    ts: str
    symbol: str
    high24h: str
    low24h: str
    close: str
    quote_vol: str = Field(alias="quoteVol")
    base_vol: str = Field(alias="baseVol")
    usdt_vol: str = Field(alias="usdtVol")
    buy_one: str = Field(alias="buyOne")
    bid_sz: str = Field(alias="bidSz")
    ask_sz: str = Field(alias="askSz")
    open_utc0: str = Field(alias="openUtc0")
    change_utc: str = Field(alias="changeUtc")
    change: str
    model_config = ConfigDict(populate_by_name=False)


class ProcessAutoTradeResponseModel(BaseModel):
    lowest_price: str
    lowest_price_time: str
    highest_price: str
    highest_price_time: str
    standard_deviation_close: str


class MinCandleResponseModel(BaseModel):
    lowest_price: str
    time: str


class MaxCandleResponseModel(BaseModel):
    highest_price: str
    time: str


class NoticesResponseModel(BaseModel):
    noticeId: str
    noticeTitle: str
    noticeDesc: str
    createTime: str
    languageType: str
    noticeUrl: str


class NoticesResponseModelV2(BaseModel):
    annId: str
    annTitle: str
    annDesc: str
    cTime: str
    language: str
    annUrl: str


class TradingIndicatorModel(BaseModel):
    highest_price: str
    highest_price_time: str
    lowest_price: str
    lowest_price_time: str
    mean: str
    standard_deviation: str


class WebSocketTickerModel(BaseModel):
    instId: str
    lastPr: float
    open24h: float
    high24h: float
    low24h: float
    change24h: float
    bidPr: float
    askPr: float
    bidSz: float
    askSz: float
    baseVolume: float
    quoteVolume: float
    openUtc: float
    changeUtc24h: float
    ts: int


class WebSocketFuturesTickerModel(BaseModel):
    instId: str
    lastPr: float
    bidPr: float
    askPr: float
    bidSz: float
    askSz: float
    open24h: float
    high24h: float
    low24h: float
    change24h: float
    fundingRate: float
    nextFundingTime: int
    markPrice: float
    indexPrice: float
    holdingAmount: float
    baseVolume: float
    quoteVolume: float
    openUtc: float
    symbolType: int
    symbol: str
    deliveryPrice: float
    ts: int


class CandleDataModel(BaseModel):
    timestamp: int = Field(description="时间戳")
    open: float = Field(description="开盘价格")
    high: float = Field(description="最高价格")
    low: float = Field(description="最低价格")
    close: float = Field(description="收盘价格")
    volume: float = Field(description="交易量")
    quote_volume: float = Field(description="计价币成交量")
    usdt_volume: float = Field(description="usdt成交量")


class SpotOrderFeeDetail(BaseModel):
    feeCoin: str
    fee: str


class SpotOrderDataModel(BaseModel):
    instId: str
    orderId: str
    clientOid: str
    size: str = Field(description="买入数量")
    newSize: str
    notional: Optional[str] = Field(default=None, description="买入金额")
    orderType: str
    force: str
    side: str
    fillPrice: Optional[str] = None
    tradeId: Optional[str] = None
    baseVolume: Optional[str] = None
    fillTime: Optional[str] = None
    fillFee: Optional[str] = None
    fillFeeCoin: Optional[str] = None
    tradeScope: Optional[str] = None
    stpMode: str
    accBaseVolume: str
    priceAvg: str
    status: str
    cTime: str
    uTime: str
    feeDetail: list[SpotOrderFeeDetail]


class FundingRateModel(BaseModel):
    symbol: str = Field(description="Trading pair symbol.")
    funding_rate: float = Field(
        default=0.0, alias="fundingRate", description="Current funding rate."
    )
    funding_rate_interval: int = Field(
        default=0,
        alias="fundingRateInterval",
        description="Interval in hours for the funding rate.",
    )
    next_update: int = Field(
        default=0,
        alias="nextUpdate",
        description="Next funding rate update time in milliseconds since Unix epoch.",
    )
    min_funding_rate: float = Field(
        default=0.0, alias="minFundingRate", description="Minimum funding rate."
    )
    max_funding_rate: float = Field(
        default=0.0, alias="maxFundingRate", description="Maximum funding rate."
    )
    model_config = ConfigDict(coerce_numbers_to_str=True, populate_by_name=True)


class FundingRateHistoryModel(BaseModel):
    symbol: str = Field(description="Trading pair symbol.")
    funding_rate: float = Field(
        default=0.0, alias="fundingRate", description="Funding rate value."
    )
    funding_time: int = Field(
        default=0,
        alias="fundingTime",
        description="Funding time in milliseconds since Unix epoch.",
    )
    model_config = ConfigDict(coerce_numbers_to_str=True, populate_by_name=True)


class CryptoFuturesCandle(BaseModel):
    # index[0]	String	时间戳, Unix时间戳的毫秒数格式，如 1597026383085
    # index[1]	String	开盘价
    # index[2]	String	最高价
    # index[3]	String	最低价
    # index[4]	String	收盘价, 最新一个收盘价可能还在持续更新，请订阅websocket跟踪最新价
    # index[5]	String	交易币成交量
    # index[6]	String	计价币成交量
    timestamp: str = Field(description="Timestamp in milliseconds since Unix epoch.")
    open: str = Field(description="Opening price of the candle.")
    high: str = Field(description="Highest price of the candle.")
    low: str = Field(description="Lowest price of the candle.")
    close: str = Field(description="Closing price of the candle.")
    volume: str = Field(description="Trading volume of the candle.")
    quote_volume: str = Field(description="Quote currency volume of the candle.")


class BitgetCandleResponse(BaseModel):
    request_time: int | str = Field(
        description="Request time in milliseconds since Unix epoch."
    )
    data: list[CryptoFuturesCandle] = Field(
        default=[],
        description="List of candle data, each containing timestamp, open, high, low, close, volume, and quote volume.",
    )


class BitgetCandleWithSymbolResponse(BitgetCandleResponse):
    symbol: str = Field(description="Symbol for the candle data.")


class ProcessAIKlineModel(BaseModel):
    #       {
    #     "timestamp": "2025-04-24 18:10:00",
    #     "close": 93268.2,
    #     "rsi": 57.94,
    #     "ma_short": 93044.9,
    #     "ma_long": 93076.53,
    #     "amplitude": 0.00277,
    #     "volume": 510.22
    #   }
    # "ema21": round(row["ema21"], 2),
    # "ema50": round(row["ema50"], 2),
    # "ema200": round(row["ema200"], 2),
    # "ema21_slope": round(row["ema21_slope"], 5),
    # "trend_status": row["trend_status"],
    # "structure_type": row["structure_type"],
    # "bb_breakout": row["bb_breakout"],
    # "volume_trend": row["volume_trend"],
    timestamp: str = Field(description="Timestamp of the candle.")
    close: float = Field(description="Closing price of the candle.")
    rsi: float = Field(description="Relative Strength Index (RSI) value.")
    high: float = Field(description="Highest price of the candle.")
    low: float = Field(description="Lowest price of the candle.")
    open: float = Field(description="Opening price of the candle.")
    ma_short: float = Field(description="Short-term moving average value.")
    ma_long: float = Field(description="Long-term moving average value.")
    amplitude: float = Field(description="Amplitude value.")
    volume: float = Field(description="Trading volume of the candle.")
    quote_volume: float = Field(description="Quote currency volume of the candle.")
    macd: float = Field(
        description="MACD line value (difference between fast and slow EMAs)."
    )
    macd_signal: float = Field(description="MACD signal line value (EMA of MACD line).")
    macd_histogram: float = Field(
        description="MACD histogram value (difference between MACD and signal line)."
    )
    ema5: float = Field(description="5-period Exponential Moving Average (EMA) value.")
    ema9: float = Field(description="9-period Exponential Moving Average (EMA) value.")
    ema13: float = Field(
        description="13-period Exponential Moving Average (EMA) value."
    )
    ema21: float = Field(
        description="21-period Exponential Moving Average (EMA) value."
    )
    ema50: float = Field(
        description="50-period Exponential Moving Average (EMA) value."
    )
    ema100: float = Field(
        description="100-period Exponential Moving Average (EMA) value."
    )
    ema200: float = Field(
        description="200-period Exponential Moving Average (EMA) value."
    )
    ema21_slope: float = Field(
        description="Slope of the 21-period EMA line (indicating trend direction)."
    )
    bb_breakout: str = Field(
        description="Bollinger Bands breakout status (e.g., breakout, no breakout)."
    )
    volume_trend: str = Field(
        description="Volume trend status (e.g., increasing, decreasing, stable)."
    )
    adx: float = Field(
        default=25.0,
        description="Average Directional Index (ADX) value for trend strength.",
    )
    di_plus: float = Field(
        default=0.0, description="Positive Directional Indicator (+DI) value."
    )
    di_minus: float = Field(
        default=0.0, description="Negative Directional Indicator (-DI) value."
    )
    # ema21_15m: float = Field(
    #     default=0.0,
    #     description="15-minute 21-period Exponential Moving Average (EMA) value.",
    # )
    # ema50_15m: float = Field(
    #     default=0.0,
    #     description="15-minute 50-period Exponential Moving Average (EMA) value.",
    # )
    # ema21_1h: float = Field(
    #     default=0.0,
    #     description="1-hour 21-period Exponential Moving Average (EMA) value.",
    # )
    # ema50_1h: float = Field(
    #     default=0.0,
    #     description="1-hour 50-period Exponential Moving Average (EMA) value.",
    # )


class ProcessAIKlineResponse(BaseModel):
    request_time: str = Field(description="Request time in ISO 8601 format.")
    symbol: str = Field(description="Symbol for the processed AI Kline data.")
    count: int = Field(default=0, description="Count of processed AI Kline data.")
    vwap: float = Field(
        default=0.0, description="Volume Weighted Average Price (VWAP) value."
    )
    volume_profiles: list[float] = Field(
        default=[],
        description="List of volume profile values for the symbol.",
    )
    data: list[ProcessAIKlineModel] = Field(
        default=[],
        description="List of processed AI Kline data, each containing timestamp, close, rsi, ma_short, ma_long, amplitude, and volume.",
    )
    latest_price: float = Field(description="Latest price of the symbol.")
    max_high: float | None = Field(
        default=None, description="Maximum high value in the data."
    )
    min_low: float | None = Field(
        default=None, description="Minimum low value in the data."
    )
    current_funding_rate: FundingRateModel | None = None
    history_funding_rates: list[FundingRateHistoryModel] = Field(
        default=[],
        description="List of historical funding rates for the symbol.",
    )
    # trigger_row: ProcessAIKlineModel | None = Field(
    #     default=None,
    #     description="Trigger row for the processed AI Kline data, if applicable.",
    # )
    # trigger_signal: int | None


class FuturesAccountInformation(BaseModel):
    margin_coin: str | None = Field(
        default="", alias="marginCoin", description="Margin coin type."
    )
    locked: str | None = Field(default="", description="Locked amount in the account.")
    available: str | None = Field(
        default="", description="Available amount in the account."
    )
    crossed_max_available: str | None = Field(
        default="",
        alias="crossedMaxAvailable",
        description="Maximum available amount for crossed margin.",
    )
    isolated_max_available: str | None = Field(
        default="",
        alias="isolatedMaxAvailable",
        description="Maximum available amount for isolated margin.",
    )
    max_transfer_out: str | None = Field(
        default="", alias="maxTransferOut", description="Maximum transfer out amount."
    )
    account_equity: str | None = Field(
        default="", alias="accountEquity", description="Total equity in the account."
    )
    usdt_equity: str | None = Field(
        default="", alias="usdtEquity", description="USDT equity in the account."
    )
    btc_equity: str | None = Field(
        default="", alias="btcEquity", description="BTC equity in the account."
    )
    crossed_risk_rate: str | None = Field(
        default="", alias="crossedRiskRate", description="Crossed risk rate."
    )
    unrealized_pl: str | None = Field(
        default="", alias="unrealizedPL", description="Unrealized profit and loss."
    )
    coupon: str | None = Field(default="", description="Coupon value.")
    union_total_magin: str | None = Field(
        default="", alias="unionTotalMagin", description="Union total margin."
    )
    union_available: str | None = Field(
        default="", alias="unionAvailable", description="Union available amount."
    )
    union_mm: str | None = Field(
        default="", alias="unionMm", description="Union maintenance margin."
    )
    asset_list: list[dict[str, str]] | None = Field(
        default=None,
        alias="assetList",
        description="List of assets in the account, each containing coin type, balance, and available amount.",
    )
    isolated_margin: str | None = Field(
        default="", alias="isolatedMargin", description="Isolated margin amount."
    )
    crossed_margin: str | None = Field(
        default="", alias="crossedMargin", description="Crossed margin amount."
    )
    crossed_unrealized_pl: str | None = Field(
        default="",
        alias="crossedUnrealizedPL",
        description="Crossed unrealized profit and loss.",
    )
    isolated_unrealized_pl: str | None = Field(
        default="",
        alias="isolatedUnrealizedPL",
        description="Isolated unrealized profit and loss.",
    )
    asset_mode: str | None = Field(
        default="", alias="assetMode", description="Asset mode (e.g., union, isolated)."
    )

    model_config = ConfigDict(coerce_numbers_to_str=True, populate_by_name=True)


class SpotAssetsModel(BaseModel):

    coin: str = Field(description="Coin type.")
    available: float = Field(description="Available amount.")
    frozen: float = Field(description="Frozen amount.")
    locked: float = Field(description="Locked amount.")
    limit_available: float | None = Field(
        default=None, alias="limitAvailable", description="Limit available amount."
    )
    u_time: int | None = Field(
        default=None, alias="uTime", description="Last update time in Unix timestamp."
    )
    model_config = ConfigDict(coerce_numbers_to_str=True, populate_by_name=True)


class SpotTradeOrderModel(BaseModel):
    # "trackingNo": "1",
    # "orderId": "1",
    # "buyFillSize": "0.0317",
    # "buyDelegateSize": "0.0317190800000000",
    # "buyPrice": "34870.7",
    # "unrealizedPL": "-0.79530295",
    # "buyTime": "1695729894873",
    # "buyFee": "-0.00001908",
    # "unrealizedPLR": "-0.07",
    # "symbol": "BTCUSDT",
    # "stopLossPrice": null,
    # "stopSurplusPrice": null,
    # "followCount": "1"
    tracking_no: str = Field(
        default="", alias="trackingNo", description="Tracking number of the order."
    )
    order_id: str = Field(
        default="", alias="orderId", description="Order ID of the trade."
    )
    buy_fill_size: float = Field(
        default=0.0,
        alias="buyFillSize",
        description="Filled size of the buy order.",
    )
    buy_delegate_size: float = Field(
        default=0.0,
        alias="buyDelegateSize",
        description="Delegated size of the buy order.",
    )
    buy_price: float = Field(
        default=0.0,
        alias="buyPrice",
        description="Price at which the buy order was executed.",
    )
    unrealized_pl: float = Field(
        default=0.0,
        alias="unrealizedPL",
        description="Unrealized profit and loss of the order.",
    )
    buy_time: int = Field(
        default=0,
        alias="buyTime",
        description="Time at which the buy order was executed.",
    )
    buy_fee: float = Field(
        default=0.0,
        alias="buyFee",
        description="Fee charged for the buy order.",
    )
    unrealized_pl_r: float = Field(
        default=0.0,
        alias="unrealizedPLR",
        description="Unrealized profit and loss ratio of the order.",
    )
    symbol: str = Field(default="", description="Trading pair symbol for the order.")
    stop_loss_price: float | None = Field(
        default=None,
        alias="stopLossPrice",
        description="Stop loss price for the order.",
    )
    stop_surplus_price: float | None = Field(
        default=None,
        alias="stopSurplusPrice",
        description="Stop surplus price for the order.",
    )
    follow_count: str = Field(
        default="",
        alias="followCount",
        description="Number of followers for the order.",
    )
    model_config = ConfigDict(coerce_numbers_to_str=True, populate_by_name=True)


class TrackingItem(BaseModel):
    trackingNo: str
    openOrderId: str
    symbol: str
    posSide: str
    openLeverage: Optional[float] = None
    openPriceAvg: Optional[float] = None
    openTime: int
    openSize: Optional[float] = None
    presetStopSurplusPrice: Optional[str] = None
    presetStopLossPrice: Optional[str] = None
    openFee: Optional[float] = None
    followCount: int
    model_config = ConfigDict(coerce_numbers_to_str=True)


class TrackingList(BaseModel):
    trackingList: Optional[list[TrackingItem]] = []
    endId: Optional[str]


class PositionInfo(BaseModel):
    marginCoin: str
    symbol: str
    holdSide: str
    openDelegateSize: float
    marginSize: float = Field(description="保证金金额")
    available: float
    locked: float
    total: float
    leverage: float
    achievedProfits: float
    openPriceAvg: float
    marginMode: str
    posMode: str
    unrealizedPL: float
    liquidationPrice: float
    keepMarginRate: float
    markPrice: float
    marginRatio: float
    breakEvenPrice: float
    totalFee: Optional[str] = None
    deductedFee: float
    cTime: int
    takeProfit: str = ""
    stopLoss: str = ""
    model_config = ConfigDict(populate_by_name=True, extra="ignore")


class FuturesFillOrderHistoryModel(BaseModel):

    trade_id: str = Field(
        default="", alias="tradeId", description="Trade ID of the filled order."
    )
    symbol: str = Field(
        default="", description="Trading pair symbol for the filled order."
    )
    order_id: str = Field(
        default="", alias="orderId", description="Order ID of the filled order."
    )
    price: float = Field(
        default=0.0, description="Price at which the order was filled."
    )
    base_volume: float = Field(
        default=0.0, alias="baseVolume", description="Base volume of the filled order."
    )
    fee_detail: list[dict[str, str]] = Field(
        default=[],
        alias="feeDetail",
        description="List of fee details for the filled order, each containing deduction status, fee coin, total deduction fee, and total fee.",
    )
    side: str = Field(
        default="", description="Side of the filled order (e.g., buy, sell)."
    )
    quote_volume: float = Field(
        default=0.0,
        alias="quoteVolume",
        description="Quote volume of the filled order.",
    )
    profit: float = Field(default=0.0, description="Profit from the filled order.")
    enter_point_source: str = Field(
        default="", alias="enterPointSource", description="Source of the entry point."
    )
    trade_side: str = Field(
        default="",
        alias="tradeSide",
        description="Trade side of the filled order. use open or close",
    )
    pos_mode: str = Field(
        default="", alias="posMode", description="Position mode of the filled order."
    )
    trade_scope: str | None = Field(
        default="", alias="tradeScope", description="Trade scope of the filled order."
    )
    c_time: int = Field(
        default=0,
        alias="cTime",
        description="Creation time of the filled order in milliseconds since Unix epoch.",
    )
    sydney_time: str = Field(
        default="",
        description="Sydney time of the filled order in ISO 8601 format.",
    )

    @model_validator(mode="after")
    def add_sydney_time(self):
        if self.c_time and self.c_time > 0:
            utc_time = datetime.fromtimestamp(self.c_time / 1000, tz=pytz.utc)
            sydney_tz = pytz.timezone("Australia/Sydney")
            sydney_time = utc_time.astimezone(sydney_tz).isoformat(timespec="minutes")
            self.sydney_time = sydney_time
        return self

    model_config = ConfigDict(coerce_numbers_to_str=True, populate_by_name=True)


class FuturesFillListModel(BaseModel):
    fillList: list[FuturesFillOrderHistoryModel] = Field(
        description="List of filled orders."
    )
    endId: str = Field(description="End ID for pagination.")


class FuturesFillOrderHistoryModelDynamoResponse(BaseModel):
    next_page_token: dict[str, Any] | None = Field(
        default=None, description="Token for the next page of results."
    )
    count: int = Field(default=0, description="Count of filled orders in the response.")
    data: list[FuturesFillOrderHistoryModel] = Field(
        default=[],
        description="List of filled orders with detailed information.",
    )


class BaseBitgetResponse(BaseModel):
    request_time: int | str = Field(
        description="Request time in milliseconds since Unix epoch.",
        validation_alias="requestTime",
    )
    code: int = Field(description="Response code from the Bitget API.")
    msg: str = Field(description="Response message from the Bitget API.")
    data: Any | None = Field(
        default=None, description="Data returned by the Bitget API."
    )


class SetTPSLResponse(BaseBitgetResponse):
    trigger_price: float
    model_config = ConfigDict(coerce_numbers_to_str=True, populate_by_name=True)


class PlaceSpotOrderResponse(BaseModel):
    order_id: str = Field(
        default="", alias="orderId", description="Order ID of the placed spot order."
    )
    client_order_id: str = Field(
        default="",
        alias="clientOid",
        description="Client order ID of the placed spot order.",
    )
    model_config = ConfigDict(coerce_numbers_to_str=True, populate_by_name=True)


class CoinBaseInformation(BaseModel):
    symbol: str = Field(description="Trading pair symbol.")
    base_coin: str = Field(
        alias="baseCoin", description="Base coin of the trading pair."
    )
    quote_coin: str = Field(
        alias="quoteCoin", description="Quote coin of the trading pair."
    )
    min_trade_amount: str = Field(
        alias="minTradeAmount", description="Minimum trade amount."
    )
    max_trade_amount: str = Field(
        alias="maxTradeAmount", description="Maximum trade amount."
    )
    taker_fee_rate: float = Field(alias="takerFeeRate", description="Taker fee rate.")
    maker_fee_rate: float = Field(alias="makerFeeRate", description="Maker fee rate.")
    price_precision: int = Field(alias="pricePrecision", description="Price precision.")
    quantity_precision: int = Field(
        alias="quantityPrecision", description="Quantity precision."
    )
    quote_precision: int = Field(alias="quotePrecision", description="Quote precision.")
    status: str = Field(description="Trading pair status.")
    min_trade_usdt: str = Field(
        alias="minTradeUSDT", description="Minimum trade amount in USDT."
    )
    buy_limit_price_ratio: str = Field(
        alias="buyLimitPriceRatio", description="Buy limit price ratio."
    )
    sell_limit_price_ratio: str = Field(
        alias="sellLimitPriceRatio", description="Sell limit price ratio."
    )
    area_symbol: str = Field(alias="areaSymbol", description="Area symbol.")
    order_quantity: str = Field(alias="orderQuantity", description="Order quantity.")
    open_time: str = Field(
        alias="openTime", description="Opening time in milliseconds since Unix epoch."
    )
    off_time: str | None = Field(
        default="", alias="offTime", description="Closing time."
    )

    model_config = ConfigDict(coerce_numbers_to_str=True, populate_by_name=True)


class FuturesContractInformation(BaseModel):
    symbol: str = Field(description="Trading pair symbol.")
    base_coin: str = Field(
        alias="baseCoin", description="Base coin of the trading pair."
    )
    quote_coin: str = Field(
        alias="quoteCoin", description="Quote coin of the trading pair."
    )
    buy_limit_price_ratio: float = Field(
        alias="buyLimitPriceRatio", description="Buy limit price ratio."
    )
    sell_limit_price_ratio: float = Field(
        alias="sellLimitPriceRatio", description="Sell limit price ratio."
    )
    fee_rate_up_ratio: float = Field(
        alias="feeRateUpRatio", description="Fee rate up ratio."
    )
    maker_fee_rate: float = Field(alias="makerFeeRate", description="Maker fee rate.")
    taker_fee_rate: float = Field(alias="takerFeeRate", description="Taker fee rate.")
    open_cost_up_ratio: float = Field(
        alias="openCostUpRatio", description="Open cost up ratio."
    )
    support_margin_coins: list[str] = Field(
        alias="supportMarginCoins", description="List of supported margin coins."
    )
    min_trade_num: float = Field(
        alias="minTradeNum", description="Minimum trade number."
    )
    price_end_step: float = Field(alias="priceEndStep", description="Price end step.")
    volume_place: float = Field(
        alias="volumePlace", description="Volume decimal places."
    )
    price_place: float = Field(alias="pricePlace", description="Price decimal places.")
    size_multiplier: float = Field(
        alias="sizeMultiplier", description="Size multiplier."
    )
    symbol_type: str = Field(
        alias="symbolType", description="Symbol type (e.g., perpetual)."
    )
    min_trade_usdt: str = Field(
        alias="minTradeUSDT", description="Minimum trade amount in USDT."
    )
    max_symbol_order_num: str = Field(
        alias="maxSymbolOrderNum", description="Maximum symbol order number."
    )
    max_product_order_num: str = Field(
        alias="maxProductOrderNum", description="Maximum product order number."
    )
    max_position_num: str = Field(
        alias="maxPositionNum", description="Maximum position number."
    )
    symbol_status: str = Field(alias="symbolStatus", description="Symbol status.")
    off_time: str = Field(alias="offTime", description="Off time.")
    limit_open_time: str = Field(alias="limitOpenTime", description="Limit open time.")
    delivery_time: str = Field(alias="deliveryTime", description="Delivery time.")
    delivery_start_time: str = Field(
        alias="deliveryStartTime", description="Delivery start time."
    )
    launch_time: str = Field(alias="launchTime", description="Launch time.")
    fund_interval: str = Field(alias="fundInterval", description="Funding interval.")
    min_lever: str = Field(alias="minLever", description="Minimum leverage.")
    max_lever: str = Field(alias="maxLever", description="Maximum leverage.")
    pos_limit: str = Field(alias="posLimit", description="Position limit.")
    maintain_time: str = Field(alias="maintainTime", description="Maintain time.")
    max_market_order_qty: str = Field(
        alias="maxMarketOrderQty", description="Maximum market order quantity."
    )
    max_order_qty: str = Field(
        alias="maxOrderQty", description="Maximum order quantity."
    )

    model_config = ConfigDict(coerce_numbers_to_str=True, populate_by_name=True)


class HistoryContractPositionsModel(BaseModel):
    # "positionId": "xxxxxxxxxxx",
    # "marginCoin": "USDT",
    # "symbol": "BTCUSDT",
    # "holdSide": "long",
    # "openAvgPrice": "32000",
    # "closeAvgPrice": "32500",
    # "marginMode": "isolated",
    # "openTotalPos": "0.01",
    # "closeTotalPos": "0.01",
    # "pnl": "14.1",
    # "netProfit": "12.1",
    # "totalFunding": "0.1",
    # "openFee": "0.01",
    # "closeFee": "0.01",
    # "posMode": "one_way_mode",
    # "cTime": "1988824171000",
    # "uTime": "1988824171000"
    position_id: str = Field(
        default="", alias="positionId", description="Position ID of the contract."
    )
    margin_coin: str = Field(
        default="", alias="marginCoin", description="Margin coin type."
    )
    symbol: str = Field(default="", description="Trading pair symbol for the contract.")
    hold_side: str = Field(
        default="",
        alias="holdSide",
        description="Hold side of the contract (e.g., long, short).",
    )
    open_avg_price: float = Field(
        default=0.0,
        alias="openAvgPrice",
        description="Average price at which the position was opened.",
    )
    close_avg_price: float = Field(
        default=0.0,
        alias="closeAvgPrice",
        description="Average price at which the position was closed.",
    )
    margin_mode: str = Field(
        default="",
        alias="marginMode",
        description="Margin mode of the contract (e.g., isolated, crossed).",
    )
    open_total_pos: float = Field(
        default=0.0,
        alias="openTotalPos",
        description="Total position size when opened.",
    )
    close_total_pos: float = Field(
        default=0.0,
        alias="closeTotalPos",
        description="Total position size when closed.",
    )
    pnl: float = Field(default=0.0, description="Profit and loss from the position.")
    net_profit: float = Field(
        default=0.0, alias="netProfit", description="Net profit from the position."
    )
    total_funding: float = Field(
        default=0.0, alias="totalFunding", description="Total funding paid or received."
    )
    open_fee: float = Field(
        default=0.0, alias="openFee", description="Fee paid when opening the position."
    )
    close_fee: float = Field(
        default=0.0, alias="closeFee", description="Fee paid when closing the position."
    )
    pos_mode: str = Field(
        default="", alias="posMode", description="Position mode (e.g., one-way, hedge)."
    )
    margin_mode: str = Field(
        default="",
        alias="marginMode",
        description="Margin mode of the contract (e.g., isolated, crossed).",
    )
    c_time: int = Field(
        default=0,
        alias="ctime",
        description="Creation time of the position in milliseconds since Unix epoch.",
    )
    c_time_datetime_str: str = Field(
        default="",
        alias="cTimeDatetimeStr",
        description="Creation time of the position in ISO 8601 format.",
    )
    u_time: int = Field(
        default=0,
        alias="utime",
        description="Last update time of the position in milliseconds since Unix epoch.",
    )
    u_time_datetime_str: str = Field(
        default="",
        alias="uTimeDatetimeStr",
        description="Last update time of the position in ISO 8601 format.",
    )
    model_config = ConfigDict(coerce_numbers_to_str=True, populate_by_name=True)

    @model_validator(mode="after")
    def convert_timestamps_to_iso(self):
        self.c_time_datetime_str = datetime.fromtimestamp(
            self.c_time / 1000, pytz.utc
        ).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        self.u_time_datetime_str = datetime.fromtimestamp(
            self.u_time / 1000, pytz.utc
        ).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        return self


class ContractTickerModel(BaseModel):
    symbol: str = Field(description="Trading pair symbol.")
    last_pr: float = Field(description="Last traded price.", alias="lastPr")
    ask_pr: float | None = Field(
        default=0.0, description="Best ask price.", alias="askPr"
    )
    bid_pr: float | None = Field(
        default=0.0, description="Best bid price.", alias="bidPr"
    )
    bid_sz: float | None = Field(
        default=0.0, description="Size at the best bid price.", alias="bidSz"
    )
    ask_sz: float | None = Field(
        default=0.0, description="Size at the best ask price.", alias="askSz"
    )
    high_24h: float | None = Field(
        default=0.0, description="Highest price in the last 24 hours.", alias="high24h"
    )
    low_24h: float | None = Field(
        default=0.0, description="Lowest price in the last 24 hours.", alias="low24h"
    )
    ts: int = Field(description="Timestamp of the ticker data.", alias="ts")
    change_24h: float | None = Field(
        default=0.0, description="Price change in the last 24 hours.", alias="change24h"
    )
    base_volume: float | None = Field(
        default=0.0,
        description="Base currency volume in the last 24 hours.",
        alias="baseVolume",
    )
    quote_volume: float | None = Field(
        default=0.0,
        description="Quote currency volume in the last 24 hours.",
        alias="quoteVolume",
    )
    usdt_volume: float | None = Field(
        default=0.0, description="USDT volume in the last 24 hours.", alias="usdtVolume"
    )
    open_utc: float | None = Field(
        default=0.0, description="Opening price in UTC.", alias="openUtc"
    )
    change_utc_24h: float | None = Field(
        default=0.0,
        description="Price change in UTC over the last 24 hours.",
        alias="changeUtc24h",
    )
    index_price: float | None = Field(
        default=0.0, description="Index price of the trading pair.", alias="indexPrice"
    )
    funding_rate: float | None = Field(
        default=0.0, description="Current funding rate.", alias="fundingRate"
    )
    holding_amount: float | None = Field(
        default=0.0, description="Total holding amount.", alias="holdingAmount"
    )
    delivery_status: str | None = Field(
        default="",
        description="Delivery status of the contract.",
        alias="deliveryStatus",
    )
    open_24h: float | None = Field(
        default=0.0, description="Opening price 24 hours ago.", alias="open24h"
    )
    mark_price: float | None = Field(
        default=0.0, description="Mark price of the contract.", alias="markPrice"
    )

    # 动态计算字段（筛选时添加）
    volatility: float | None = Field(
        default=None, description="Calculated 24h volatility ratio."
    )
    spread_ratio: float | None = Field(
        default=None, description="Calculated bid-ask spread ratio."
    )

    model_config = ConfigDict(coerce_numbers_to_str=True, populate_by_name=True)


class PriceDepthModel(BaseModel):
    price: float = Field(description="Price level.")
    size: float = Field(description="Size at the price level.")
    model_config = ConfigDict(coerce_numbers_to_str=True, populate_by_name=True)


class SpotOrderBookModel(BaseModel):
    symbol: str = Field(description="Trading pair symbol.")
    asks: list[float] = Field(
        default=[],
        description="List of ask orders, each containing price and quantity.",
    )
    bids: list[float] = Field(
        default=[],
        description="List of bid orders, each containing price and quantity.",
    )
    ts: int = Field(description="Timestamp of the order book data in milliseconds.")

    model_config = ConfigDict(coerce_numbers_to_str=True, populate_by_name=True)


class MarketFillModel(BaseModel):
    symbol: str
    tradeId: str
    side: str
    price: str
    price: str
    size: str
    ts: str
    model_config = ConfigDict(coerce_numbers_to_str=True, populate_by_name=True)


class MarketMergeDepthModel(BaseModel):
    symbol: str
    asks: list[PriceDepthModel]
    bids: list[PriceDepthModel]
    precision: str
    scale: str
    isMaxPrecision: bool
    ts: str
    model_config = ConfigDict(coerce_numbers_to_str=True, populate_by_name=True)


class SignalDataModel(BaseModel):
    timestamp: Optional[int] = None
    signal: Optional[int] = None


class SignalsModel(BaseModel):
    buy_signals: list[SignalDataModel] = deque([], maxlen=10)
    sell_signals: list[SignalDataModel] = deque([], maxlen=10)
