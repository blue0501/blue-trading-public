# blue-trading-public

Open-source Bitget USDT-M futures bot. Single Docker container; trailing
stop-loss + EMA / HMM trend strategies; daily auto-scanning of the top
volume coins; local SQLite for state.

> **Disclaimer:** trading futures with leverage can lose your entire
> deposit. This software is provided as-is for educational purposes.
> You are responsible for the keys you give it and the trades it places.

## Quick start

1. **Sign up for a Bitget account** (referral, optional but appreciated):
   <https://www.abcdstable.com/zh-CN/referral/register?clacCode=3SEGY99S&from=%2Fzh-CN%2Fevents%2Freferral-all-program&source=events&utmSource=PremierInviter>

2. **Create an API key** at <https://www.bitget.com/account/newapi>
   with **read + futures-trade** permission. Save the key, secret, and
   passphrase.

3. **Configure**:

   ```bash
   cp docker/futures-monitor/.env.example docker/futures-monitor/.env
   # then edit docker/futures-monitor/.env and fill in:
   #   bitget_api_key, bitget_secret_key, bitget_password
   #   TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID  (optional)
   ```

4. **Run** (one-shot, no compose):

   ```bash
   docker build -f docker/futures-monitor/Dockerfile -t futures-monitor:local .
   docker run --rm --name futures-monitor-local \
       --env-file docker/futures-monitor/.env \
       -v "$(pwd)/docker/futures-monitor/data:/app/data" \
       futures-monitor:local
   ```

   Or with docker compose (recommended — handles the volume + restart):

   ```bash
   cd docker/futures-monitor
   docker compose up -d --build
   docker compose logs -f
   ```

5. **No Bitget account yet?** Leave `bitget_api_key` / `bitget_secret_key`
   / `bitget_password` empty in `.env` and run anyway. The container
   boots in **signal-only mode**: it connects to public market data,
   runs the daily coin scanner, and posts strategy signals to Telegram
   (if configured) — but does not place any orders. Useful for
   evaluating the strategy before you fund a live account.

## Run modes

| Mode | Triggered by | What runs |
| --- | --- | --- |
| **Full** | all three `bitget_*` vars set | WS public + private, position polling, trailing stop-loss, auto-order, daily scanner |
| **Signal-only** | any `bitget_*` var empty | WS public only, daily scanner, strategy signals → Telegram (no orders, no account access) |

## What it does

- Polls open futures positions from Bitget every 60s (full mode only).
- Subscribes to live tickers for held positions and runs a **1% trailing
  stop-loss** that ratchets in your favour. State persists in
  `/app/data/trading.db` (SQLite, mounted as a volume).
- Optional: with `STRATEGY_ENABLED=true`, a **daily coin scanner** picks
  ~8 top-volume coins, runs walk-forward backtest validation on Binance
  data, and assigns each one a strategy (`1h` EMA crossover or
  `hmm_15m` HMM-gated 15m pullback). Signals are executed automatically
  as market or limit (maker) orders sized at `STRATEGY_POSITION_PCT` of
  account equity.
- Telegram notifications for every fill, trailing-stop update, and close.

## Directory layout

```
app/
  bitget_connector/     # REST + WebSocket clients (CCXT-based)
  database/sqlite_store.py   # local SQLite KV used by the monitor
  futures_monitor/
    main.py             # entry point: WS connect → monitor → daily rescan
    monitor.py          # position polling + trailing stop-loss + signal exec
    strategy.py         # EMA / HMM strategy logic
    coin_scanner.py     # daily TOP-N scanner
    daily_optimize.py   # per-coin grid search + HMM training
    walk_forward.py     # CPCV-style validation on Binance OHLCV
    notifications.py    # Telegram helpers
    config.py           # all knobs read from env
docker/futures-monitor/
  Dockerfile
  docker-compose.yml
  .env.example
requirements.txt
```

## Configuration

All knobs are environment variables — see
[`docker/futures-monitor/.env.example`](docker/futures-monitor/.env.example)
for the full list. Highlights:

| Var | Default | Purpose |
| --- | --- | --- |
| `STOP_LOSS_THRESHOLD` | `0.01` | trailing stop trigger (1%) |
| `STRATEGY_ENABLED` | `false` | flip to `true` to enable auto-trading |
| `STRATEGY_LEVERAGE` | `5` | leverage applied per signal |
| `STRATEGY_POSITION_PCT` | `0.3` | fraction of equity per trade |
| `STRATEGY_MIN_BALANCE` | `30` | below this, signal-only (no order) |
| `SQLITE_DB_PATH` | `/app/data/trading.db` | inside-container path |
| `LOG_LEVEL` | `INFO` | `DEBUG` for verbose strategy/HTTP logs |

## License

MIT — see [LICENSE](LICENSE).
