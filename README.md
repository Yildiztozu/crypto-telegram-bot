# Crypto Signal Bot

A private Telegram crypto signal bot that watches Binance spot pairs, runs multi-timeframe technical analysis, and can optionally use Gemini for short BUY / HOLD / SELL comments.

## Features

- Telegram commands: `/start`, `/add`, `/remove`, `/list`, `/status`
- Binance spot market data through `ccxt`
- RSI, MACD, Bollinger Bands, EMA9/21/50, and volume analysis
- Weighted scoring across 15m, 1h, 4h, and 1d timeframes
- SQLite watchlist storage
- Optional Gemini AI analysis

## Python Version

Use **Python 3.11.x**.

Python 3.11 is recommended because the technical analysis dependency `pandas-ta` is more reliable with the pinned `numpy` and `pandas` versions in this project.

## Installation Without venv

Install Python 3.11 from the official Python website:

https://www.python.org/downloads/release/python-3119/

During installation on Windows, enable **Add python.exe to PATH**.

After installing Python, open PowerShell in the project folder and run:

```powershell
py -3.11 -m pip install --upgrade pip
py -3.11 -m pip install -r requirements.txt
```

## Environment Variables

Create a `.env` file in the project folder:

```env
BOT_TOKEN=your_telegram_bot_token
GEMINI_API_KEY=your_gemini_api_key
YOUR_USER_ID=your_telegram_user_id
EXTRA_USER_ID=optional_second_telegram_user_id
```

`GEMINI_API_KEY` is optional. If it is missing, the bot uses its built-in fallback analysis text.

## Run

```powershell
py -3.11 eski.py
```

## Telegram Commands

- `/start` - Show bot information and command list
- `/add BTC` - Add `BTC/USDT` to your watchlist
- `/remove BTC` - Remove `BTC/USDT` from your watchlist
- `/list` - Show your watchlist
- `/status` - Run instant analysis for all watched coins

## GitHub Notes

Do not upload these local/private files:

- `.env`
- `bot.log`
- `watchlist.db`

If you use Git, add them to `.gitignore` before pushing the project.
