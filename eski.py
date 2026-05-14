import asyncio
import sqlite3
import ccxt
import pandas as pd
import pandas_ta as ta
import os
import logging
from datetime import datetime
from google import genai
from aiogram import Bot, Dispatcher
from aiogram.filters import Command
from aiogram.types import Message
from dotenv import load_dotenv

# ═══════════════════════════════════════════════════════════════
# LOGGING
# ═══════════════════════════════════════════════════════════════
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('bot.log', encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

load_dotenv()

# ═══════════════════════════════════════════════════════════════
# CONSTANT SETTINGS
# ═══════════════════════════════════════════════════════════════
BOT_TOKEN      = os.getenv("BOT_TOKEN")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
YOUR_USER_ID   = int(os.getenv("YOUR_USER_ID", "0"))
EXTRA_USER_ID  = int(os.getenv("EXTRA_USER_ID", "0"))

if YOUR_USER_ID == 0:
    raise ValueError("YOUR_USER_ID is not defined in .env!")

AUTHORIZED_USERS = [YOUR_USER_ID]
if EXTRA_USER_ID:
    AUTHORIZED_USERS.append(EXTRA_USER_ID)

logger.info(f"✅ Authorized users: {AUTHORIZED_USERS}")

# ═══════════════════════════════════════════════════════════════
# EXCHANGE
# ═══════════════════════════════════════════════════════════════
exchange = ccxt.binance({
    'enableRateLimit': True,
    'options': {'defaultType': 'spot'}
})

async def validate_symbol(symbol: str):
    try:
        s = symbol.upper().strip()
        if "/" not in s:
            s = f"{s[:-4]}/USDT" if s.endswith("USDT") else f"{s}/USDT"
        if not hasattr(validate_symbol, "markets"):
            validate_symbol.markets = await asyncio.to_thread(exchange.load_markets)
        return s if s in validate_symbol.markets else None
    except Exception as e:
        logger.error(f"Symbol validation error: {e}")
        return None

# ═══════════════════════════════════════════════════════════════
# TECHNICAL ANALYSIS - Multiple Indicators + Multiple Timeframes
# ═══════════════════════════════════════════════════════════════

def analyze_timeframe(symbol: str, timeframe: str, limit: int = 150):
    """
    Full technical analysis for one timeframe.
    RSI + MACD + Bollinger Bands + EMA9/21/50 + Volume
    Each indicator is included in the scoring system.
    """
    try:
        bars = exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
        if len(bars) < 60:
            return None

        df = pd.DataFrame(bars, columns=['ts', 'open', 'high', 'low', 'close', 'volume'])

        # Indicators
        df['rsi']         = ta.rsi(df['close'], length=14)
        df['ema9']        = ta.ema(df['close'], length=9)
        df['ema21']       = ta.ema(df['close'], length=21)
        df['ema50']       = ta.ema(df['close'], length=50)

        macd_df           = ta.macd(df['close'], fast=12, slow=26, signal=9)
        df['macd']        = macd_df['MACD_12_26_9']
        df['macd_signal'] = macd_df['MACDs_12_26_9']
        df['macd_hist']   = macd_df['MACDh_12_26_9']

        bb_df             = ta.bbands(df['close'], length=20, std=2)
        # Column names can change by pandas_ta version, so detect them dynamically.
        bb_upper_col = next((c for c in bb_df.columns if c.startswith('BBU')), None)
        bb_lower_col = next((c for c in bb_df.columns if c.startswith('BBL')), None)
        bb_mid_col   = next((c for c in bb_df.columns if c.startswith('BBM')), None)
        if not all([bb_upper_col, bb_lower_col, bb_mid_col]):
            logger.error(f"{symbol} [{timeframe}] BB columns not found: {list(bb_df.columns)}")
            return None
        df['bb_upper']    = bb_df[bb_upper_col]
        df['bb_lower']    = bb_df[bb_lower_col]
        df['bb_mid']      = bb_df[bb_mid_col]

        df['vol_ma']      = df['volume'].rolling(20).mean()

        last = df.iloc[-1]
        prev = df.iloc[-2]

        price          = float(last['close'])
        rsi            = float(last['rsi'])
        rsi_prev       = float(prev['rsi'])
        ema9           = float(last['ema9'])
        ema21          = float(last['ema21'])
        ema50          = float(last['ema50'])
        macd_val       = float(last['macd'])
        macd_sig       = float(last['macd_signal'])
        macd_hist      = float(last['macd_hist'])
        macd_hist_prev = float(prev['macd_hist'])
        bb_upper       = float(last['bb_upper'])
        bb_lower       = float(last['bb_lower'])
        bb_mid         = float(last['bb_mid'])
        volume         = float(last['volume'])
        vol_ma         = float(last['vol_ma'])

        # Derived calculations
        bb_pos    = (price - bb_lower) / (bb_upper - bb_lower) * 100 if (bb_upper - bb_lower) > 0 else 50
        bb_width  = (bb_upper - bb_lower) / bb_mid * 100 if bb_mid > 0 else 0

        trend_up   = ema9 > ema21 > ema50
        trend_down = ema9 < ema21 < ema50

        macd_bullish  = macd_val > macd_sig and macd_hist > 0
        macd_bearish  = macd_val < macd_sig and macd_hist < 0
        macd_cross_up = macd_hist > 0 and macd_hist_prev <= 0
        macd_cross_dn = macd_hist < 0 and macd_hist_prev >= 0

        vol_ratio = round(volume / vol_ma, 2) if vol_ma > 0 else 1.0
        vol_surge = vol_ratio >= 1.5

        rsi_dir = ("RISING" if rsi > rsi_prev + 0.5
                   else "FALLING" if rsi < rsi_prev - 0.5
                   else "FLAT")
        rsi_dir_emoji = "📈" if rsi_dir == "RISING" else ("📉" if rsi_dir == "FALLING" else "➡️")

        # Scoring system
        # BUY direction is positive, SELL direction is negative.
        score = 0

        # RSI
        if rsi < 25:      score += 3
        elif rsi < 30:    score += 2
        elif rsi < 40:    score += 1
        elif rsi > 75:    score -= 3
        elif rsi > 70:    score -= 2
        elif rsi > 60:    score -= 1

        # MACD
        if macd_cross_up:   score += 2
        elif macd_bullish:  score += 1
        if macd_cross_dn:   score -= 2
        elif macd_bearish:  score -= 1

        # EMA trend
        if trend_up:    score += 2
        elif trend_down: score -= 2

        # Bollinger Bands
        if bb_pos < 10:    score += 2
        elif bb_pos < 20:  score += 1
        elif bb_pos > 90:  score -= 2
        elif bb_pos > 80:  score -= 1

        # Volume confirmation strengthens the current direction.
        if vol_surge and score > 0: score += 1
        if vol_surge and score < 0: score -= 1

        return {
            "timeframe":      timeframe,
            "price":          price,
            "rsi":            round(rsi, 2),
            "rsi_dir":        rsi_dir,
            "rsi_dir_emoji":  rsi_dir_emoji,
            "ema9":           round(ema9, 4),
            "ema21":          round(ema21, 4),
            "ema50":          round(ema50, 4),
            "macd":           round(macd_val, 6),
            "macd_signal":    round(macd_sig, 6),
            "macd_hist":      round(macd_hist, 6),
            "macd_bullish":   macd_bullish,
            "macd_bearish":   macd_bearish,
            "macd_cross_up":  macd_cross_up,
            "macd_cross_dn":  macd_cross_dn,
            "bb_upper":       round(bb_upper, 4),
            "bb_lower":       round(bb_lower, 4),
            "bb_mid":         round(bb_mid, 4),
            "bb_pos":         round(bb_pos, 1),
            "bb_width":       round(bb_width, 2),
            "volume":         round(volume, 2),
            "vol_ma":         round(vol_ma, 2),
            "vol_ratio":      vol_ratio,
            "vol_surge":      vol_surge,
            "trend_up":       trend_up,
            "trend_down":     trend_down,
            "trend_mixed":    not trend_up and not trend_down,
            "score":          score,
        }

    except Exception as e:
        logger.error(f"{symbol} [{timeframe}] analysis error: {e}")
        return None


def get_signal(symbol: str):
    """
    Analyzes the 15m, 1h, 4h, and 1d timeframes.
    Each timeframe is weighted, with longer timeframes carrying more weight.
    Generates a signal from the weighted total score and timeframe agreement.

    Signal thresholds:
      >= +8 points + 2 bullish TFs  -> STRONG BUY
      >= +4 points + 1 bullish TF   -> BUY
      <= -8 points + 2 bearish TFs  -> STRONG SELL
      <= -4 points + 1 bearish TF   -> SELL
      Other                         -> Neutral, no signal
    """
    try:
        timeframe_config = {
            "15m": {"limit": 150, "weight": 1},
            "1h":  {"limit": 150, "weight": 2},
            "4h":  {"limit": 100, "weight": 3},
            "1d":  {"limit": 60,  "weight": 4},
        }

        results       = {}
        total_score   = 0
        bull_tf_count = 0
        bear_tf_count = 0

        for tf, cfg in timeframe_config.items():
            r = analyze_timeframe(symbol, tf, cfg["limit"])
            if r:
                results[tf]   = r
                total_score  += r["score"] * cfg["weight"]
                if r["score"] >= 2:  bull_tf_count += 1
                if r["score"] <= -2: bear_tf_count += 1

        if not results or "15m" not in results:
            return None

        # Reference price: use 1h if available, otherwise 15m.
        ref   = results.get("1h") or results["15m"]
        price = ref["price"]

        signal   = None
        strength = ""

        if total_score >= 8 and bull_tf_count >= 2:
            signal   = "🟢 STRONG BUY"
            strength = f"Strong multi-timeframe buying pressure (score: +{total_score}, {bull_tf_count} TFs aligned)"
        elif total_score >= 4 and bull_tf_count >= 1:
            signal   = "🟡 BUY"
            strength = f"Medium-strength buy signal (score: +{total_score})"
        elif total_score <= -8 and bear_tf_count >= 2:
            signal   = "🔴 STRONG SELL"
            strength = f"Strong multi-timeframe selling pressure (score: {total_score}, {bear_tf_count} TFs aligned)"
        elif total_score <= -4 and bear_tf_count >= 1:
            signal   = "🟠 SELL"
            strength = f"Medium-strength sell signal (score: {total_score})"

        if not signal:
            logger.debug(f"{symbol} | Score={total_score} - no signal (neutral)")
            return None

        logger.info(
            f"{symbol} | {signal} | Score={total_score} | "
            f"BullTF={bull_tf_count} | BearTF={bear_tf_count}"
        )

        return {
            "signal":        signal,
            "strength":      strength,
            "price":         price,
            "total_score":   total_score,
            "bull_tf_count": bull_tf_count,
            "bear_tf_count": bear_tf_count,
            "tf":            results,
            "ref":           ref,
        }

    except Exception as e:
        logger.error(f"{symbol} signal error: {e}")
        return None


# ═══════════════════════════════════════════════════════════════
# AI ANALYST - Gemini 2.0 Flash
# Reviews all timeframe data and returns a BUY / HOLD / SELL decision.
# ═══════════════════════════════════════════════════════════════

class AIAnalyst:
    def __init__(self):
        self.client       = None
        self.last_calls   = {}  # symbol -> datetime, separate rate limit per symbol
        self.min_interval = 180  # seconds

        if GEMINI_API_KEY:
            try:
                self.client = genai.Client(api_key=GEMINI_API_KEY)
                logger.info("✅ Gemini 2.0 Flash is active.")
            except Exception as e:
                logger.error(f"AI could not be initialized: {e}")
        else:
            logger.warning("⚠️ GEMINI_API_KEY is missing, AI is disabled.")

    def _can_call(self, symbol: str) -> bool:
        last = self.last_calls.get(symbol)
        if not last:
            return True
        return (datetime.now() - last).total_seconds() >= self.min_interval

    def _build_prompt(self, symbol: str, data: dict) -> str:
        """
        Detailed prompt containing all timeframe data.
        The AI must return one clear decision: BUY, HOLD, or SELL.
        """
        tf  = data["tf"]
        sig = data["signal"]
        sc  = data["total_score"]

        lines = [
            "You are an experienced cryptocurrency technical analyst.",
            f"Review the multi-timeframe analysis data below for '{symbol}'",
            "and give one clear trading decision: BUY, HOLD, or SELL.",
            "",
            "## SUMMARY",
            f"- Price: ${data['price']:,.4f}",
            f"- System Signal: {sig}",
            f"- Weighted Total Score: {sc}  (positive=buying pressure, negative=selling pressure)",
            f"- Bullish TF Count: {data['bull_tf_count']}",
            f"- Bearish TF Count: {data['bear_tf_count']}",
            "",
        ]

        for tf_name in ["1d", "4h", "1h", "15m"]:
            r = tf.get(tf_name)
            if not r:
                continue
            trend_str  = "UP ⬆️" if r['trend_up'] else ("DOWN ⬇️" if r['trend_down'] else "MIXED ↔️")
            macd_str   = ("🟢 Crossover UP" if r['macd_cross_up'] else
                          "🔴 Crossover DOWN" if r['macd_cross_dn'] else
                          "🟢 Bullish" if r['macd_bullish'] else "🔴 Bearish")
            bb_comment = ("Below the band -> oversold" if r['bb_pos'] < 20
                          else "Above the band -> overbought" if r['bb_pos'] > 80
                          else "Middle zone")
            lines += [
                f"## {tf_name.upper()} (Score: {r['score']:+d})",
                f"- RSI: {r['rsi']} — {r['rsi_dir']}",
                f"- EMA9/21/50: {r['ema9']} / {r['ema21']} / {r['ema50']} → Trend: {trend_str}",
                f"- MACD: {macd_str} (Histogram: {r['macd_hist']:+.6f})",
                f"- Bollinger: at {r['bb_pos']:.1f}% — {bb_comment}",
                f"  (Lower: {r['bb_lower']} | Middle: {r['bb_mid']} | Upper: {r['bb_upper']})",
                f"- Volume: {r['vol_ratio']}x average {'⚡ HIGH VOLUME' if r['vol_surge'] else '(normal)'}",
                "",
            ]

        lines += [
            "## TASK",
            "1. Evaluate whether the timeframes agree with each other.",
            "2. Consider the possibility of a fakeout.",
            "3. Check whether volume, trend, and momentum point in the same direction.",
            "4. Write your comment in English, using at most 3-4 short sentences.",
            "5. The final line MUST use this exact format:",
            "   Decision: BUY  or  Decision: HOLD  or  Decision: SELL",
        ]

        return "\n".join(lines)

    def _fallback(self, data: dict) -> str:
        """Return a static comment based on score and signal if AI is unavailable."""
        sc  = data["total_score"]
        sig = data["signal"]
        btf = data["bull_tf_count"]
        atf = data["bear_tf_count"]

        if "STRONG BUY" in sig:
            return (f"The weighted score is +{sc}, showing strong buying pressure across {btf} timeframes. "
                    f"RSI, MACD, and EMA trend appear to be aligned in the same direction. "
                    f"If volume confirms the move, an entry can be considered.\nDecision: BUY")
        elif "BUY" in sig:
            return (f"The weighted score is +{sc}, giving a medium-strength buy signal. "
                    f"Not all indicators are fully aligned, so position sizing should be careful.\nDecision: BUY")
        elif "STRONG SELL" in sig:
            return (f"The weighted score is {sc}, showing strong selling pressure across {atf} timeframes. "
                    f"If a long position is open, closing it may be reasonable.\nDecision: SELL")
        elif "SELL" in sig:
            return (f"The weighted score is {sc}, giving a medium-strength sell signal. "
                    f"The indicators are not fully aligned, so avoid rushing.\nDecision: SELL")
        return "The data does not show a clear direction.\nDecision: HOLD"

    async def analyze(self, symbol: str, data: dict) -> str:
        if not self.client:
            return self._fallback(data)

        if not self._can_call(symbol):
            logger.info(f"AI rate-limit ({symbol}) — fallback")
            return self._fallback(data)

        prompt = self._build_prompt(symbol, data)

        for attempt in range(2):  # Maximum 2 attempts
            try:
                response = await asyncio.to_thread(
                    self.client.models.generate_content,
                    model="gemini-1.5-flash",
                    contents=prompt
                )
                self.last_calls[symbol] = datetime.now()
                return response.text.strip()
            except Exception as e:
                err_str = str(e)
                if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
                    if attempt == 0:
                        logger.warning(f"AI 429 error ({symbol}), waiting 15s before retry...")
                        await asyncio.sleep(15)
                        continue
                    else:
                        logger.error(f"AI quota exhausted ({symbol}), using fallback.")
                else:
                    logger.error(f"AI error ({symbol}): {e}")
                return self._fallback(data)


ai_analyst = AIAnalyst()


# ═══════════════════════════════════════════════════════════════
# DATABASE
# ═══════════════════════════════════════════════════════════════

class Database:
    def __init__(self):
        self.db_path = "watchlist.db"
        self._migrate_db()
        self._init_db()

    def _migrate_db(self):
        if os.path.exists(self.db_path):
            try:
                with sqlite3.connect(self.db_path) as conn:
                    cursor  = conn.execute("PRAGMA table_info(watchlist)")
                    columns = [col[1] for col in cursor.fetchall()]
                    if 'user_id' not in columns:
                        import shutil
                        shutil.copy(self.db_path, f"{self.db_path}.backup")
                        conn.execute("DROP TABLE IF EXISTS watchlist")
                        logger.info("🔄 Old DB was backed up, creating the new structure.")
            except Exception as e:
                logger.error(f"Migration error: {e}")

    def _init_db(self):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS watchlist (
                    user_id     INTEGER,
                    symbol      TEXT,
                    last_signal TEXT    DEFAULT 'NONE',
                    last_price  REAL    DEFAULT 0,
                    added_date  TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (user_id, symbol)
                )
            """)
        logger.info("✅ Database is ready.")

    async def add_coin(self, user_id, symbol):
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.execute(
                    "INSERT OR IGNORE INTO watchlist (user_id, symbol) VALUES (?, ?)",
                    (user_id, symbol)
                )
            return True
        except Exception as e:
            logger.error(f"DB add error: {e}")
            return False

    async def remove_coin(self, user_id, symbol):
        try:
            with sqlite3.connect(self.db_path) as conn:
                c = conn.execute(
                    "DELETE FROM watchlist WHERE user_id=? AND symbol=?",
                    (user_id, symbol)
                )
            return c.rowcount > 0
        except Exception as e:
            logger.error(f"DB remove error: {e}")
            return False

    async def get_user_coins(self, user_id):
        try:
            with sqlite3.connect(self.db_path) as conn:
                return conn.execute(
                    "SELECT symbol, last_signal FROM watchlist WHERE user_id=?",
                    (user_id,)
                ).fetchall()
        except Exception as e:
            logger.error(f"DB read error: {e}")
            return []

    async def get_all_coins_for_monitor(self):
        try:
            with sqlite3.connect(self.db_path) as conn:
                return conn.execute(
                    "SELECT user_id, symbol, last_signal FROM watchlist"
                ).fetchall()
        except Exception as e:
            logger.error(f"DB read error: {e}")
            return []

    async def update_signal(self, user_id, symbol, signal, price):
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.execute(
                    "UPDATE watchlist SET last_signal=?, last_price=? WHERE user_id=? AND symbol=?",
                    (signal, price, user_id, symbol)
                )
        except Exception as e:
            logger.error(f"DB update error: {e}")


db = Database()


# ═══════════════════════════════════════════════════════════════
# MESSAGE FORMAT
# ═══════════════════════════════════════════════════════════════

def format_tf_summary(tf_data: dict) -> str:
    """One-line summary per timeframe for Telegram messages."""
    lines = []
    for tf_name in ["15m", "1h", "4h", "1d"]:
        r = tf_data.get(tf_name)
        if not r:
            continue
        trend_e  = "⬆️" if r['trend_up'] else ("⬇️" if r['trend_down'] else "↔️")
        macd_e   = "🟢" if r['macd_bullish'] or r['macd_cross_up'] else "🔴"
        vol_e    = "⚡" if r['vol_surge'] else "·"
        score_s  = f"+{r['score']}" if r['score'] > 0 else str(r['score'])
        lines.append(
            f"  `{tf_name}` {trend_e} RSI:`{r['rsi']}` "
            f"MACD:{macd_e} BB:%`{r['bb_pos']}` "
            f"Vol:{vol_e}×`{r['vol_ratio']}` [{score_s}]"
        )
    return "\n".join(lines)


async def send_signal(user_id: int, symbol: str, data: dict):
    """Send the signal, timeframe summary, and AI decision."""
    try:
        ai_text    = await ai_analyst.analyze(symbol, data)
        sig        = data["signal"]
        price      = data["price"]
        score      = data["total_score"]
        score_str  = f"+{score}" if score > 0 else str(score)
        emoji      = "🚀" if "STRONG" in sig else "⚡"
        tf_summary = format_tf_summary(data["tf"])

        text = (
            f"{emoji} *{symbol}*\n"
            f"━━━━━━━━━━━━━━━━━━\n"
            f"📊 Signal: *{sig}*\n"
            f"💡 _{data['strength']}_\n\n"
            f"💰 Price: `${price:,.4f}`\n"
            f"🎯 Weighted Score: `{score_str}`\n\n"
            f"📐 *Timeframe Analysis:*\n"
            f"{tf_summary}\n\n"
            f"🤖 *AI Decision:*\n"
            f"{ai_text}\n\n"
            f"⏰ `{datetime.now().strftime('%d.%m.%Y %H:%M:%S')}`"
        )

        await bot.send_message(user_id, text, parse_mode="Markdown")

    except Exception as e:
        logger.error(f"Message sending error (uid={user_id}): {e}")


# ═══════════════════════════════════════════════════════════════
# TELEGRAM BOT
# ═══════════════════════════════════════════════════════════════

bot = Bot(token=BOT_TOKEN)
dp  = Dispatcher()

def is_authorized(user_id): return user_id in AUTHORIZED_USERS


@dp.message(Command("start"))
async def cmd_start(message: Message):
    if not is_authorized(message.from_user.id):
        await message.answer("⛔ This bot is private. You are not authorized.")
        return
    await message.answer(
        "🤖 *Crypto Signal Bot v2*\n\n"
        "📊 *Analysis Engine:*\n"
        "• RSI + MACD + Bollinger Bands + EMA9/21/50\n"
        "• 4 Timeframe: 15m / 1h / 4h / 1d\n"
        "• Volume confirmation (1.5× MA)\n"
        "• Weighted scoring system\n"
        "• Gemini 2.0 Flash → BUY / HOLD / SELL decision\n\n"
        "📋 *Commands:*\n"
        "• `/add BTC` — Add a coin to the watchlist\n"
        "• `/remove BTC` — Remove a coin\n"
        "• `/list` — Show watchlist\n"
        "• `/status` — Run instant analysis\n\n"
        "⚙️ *Signal Thresholds:*\n"
        "• Score ≥ +8 + 2 TF → 🟢 STRONG BUY\n"
        "• Score ≥ +4 + 1 TF → 🟡 BUY\n"
        "• Score ≤ -4 + 1 TF → 🟠 SELL\n"
        "• Score ≤ -8 + 2 TF → 🔴 STRONG SELL",
        parse_mode="Markdown"
    )


@dp.message(Command("add"))
async def cmd_add(message: Message):
    user_id = message.from_user.id
    if not is_authorized(user_id): return

    args = message.text.split()
    if len(args) < 2:
        await message.answer("❌ Usage: `/add BTC` or `/add BTCUSDT`", parse_mode="Markdown")
        return

    valid = await validate_symbol(args[1])
    if not valid:
        await message.answer(f"❌ `{args[1]}` is an invalid symbol!", parse_mode="Markdown")
        return

    if await db.add_coin(user_id, valid):
        await message.answer(f"✅ *{valid}* was added to the watchlist.", parse_mode="Markdown")
        await message.answer("🔍 Running analysis... (4 timeframes × 4 indicators)")
        data = await asyncio.to_thread(get_signal, valid)
        if data:
            await send_signal(user_id, valid, data)
        else:
            await message.answer(
                f"ℹ️ *{valid}* does not have a clear signal right now.\nIndicators are in the neutral zone.",
                parse_mode="Markdown"
            )
    else:
        await message.answer("ℹ️ Already in the list or an error occurred.")


@dp.message(Command("remove"))
async def cmd_remove(message: Message):
    user_id = message.from_user.id
    if not is_authorized(user_id): return

    args = message.text.split()
    if len(args) < 2:
        await message.answer("❌ Usage: `/remove BTC`", parse_mode="Markdown")
        return

    coin = args[1].upper()
    if "/" not in coin:
        coin = f"{coin}/USDT"

    if await db.remove_coin(user_id, coin):
        await message.answer(f"🗑️ *{coin}* was removed from the list.", parse_mode="Markdown")
    else:
        await message.answer("❌ This coin is not in the list.")


@dp.message(Command("list"))
async def cmd_list(message: Message):
    user_id = message.from_user.id
    if not is_authorized(user_id): return

    coins = await db.get_user_coins(user_id)
    if not coins:
        await message.answer("📭 Your watchlist is empty.\nAdd one with: `/add BTC`", parse_mode="Markdown")
        return

    text = "📋 *Your Watchlist:*\n\n"
    for sym, last_sig in coins:
        text += f"• `{sym}` — Last: {last_sig}\n"
    await message.answer(text, parse_mode="Markdown")


@dp.message(Command("status"))
async def cmd_status(message: Message):
    user_id = message.from_user.id
    if not is_authorized(user_id): return

    coins = await db.get_user_coins(user_id)
    if not coins:
        await message.answer("📭 Your list is empty!")
        return

    await message.answer(
        f"🔍 *Analyzing {len(coins)} coins...*\n"
        f"_(Each one uses 4 TF × 4 indicators, so this may take a moment)_",
        parse_mode="Markdown"
    )

    for sym, _ in coins:
        data = await asyncio.to_thread(get_signal, sym)
        if data:
            await send_signal(user_id, sym, data)
        else:
            await message.answer(
                f"`{sym}`: No signal (neutral zone)",
                parse_mode="Markdown"
            )
        await asyncio.sleep(3)


# ═══════════════════════════════════════════════════════════════
# MONITOR - Scans every 5 minutes.
# ═══════════════════════════════════════════════════════════════

async def monitor():
    logger.info("🔄 Monitor started (5-minute interval | 4 TF + 4 indicators)")

    while True:
        try:
            all_items = await db.get_all_coins_for_monitor()

            if not all_items:
                await asyncio.sleep(60)
                continue

            logger.info(f"🔍 Checking {len(all_items)} watchlist entries...")

            for user_id, symbol, last_sig in all_items:
                try:
                    data = await asyncio.to_thread(get_signal, symbol)

                    if data and data["signal"] != last_sig:
                        logger.info(
                            f"🚨 New signal: {symbol} → {data['signal']} (uid={user_id})"
                        )
                        await send_signal(user_id, symbol, data)
                        await db.update_signal(user_id, symbol, data["signal"], data["price"])

                    await asyncio.sleep(3)

                except Exception as e:
                    logger.error(f"{symbol} check error (uid={user_id}): {e}")
                    continue

            await asyncio.sleep(300)

        except Exception as e:
            logger.error(f"Monitor error: {e}")
            await asyncio.sleep(60)


# ═══════════════════════════════════════════════════════════════
# STARTUP
# ═══════════════════════════════════════════════════════════════

async def main():
    asyncio.create_task(monitor())
    logger.info(f"✅ Bot started | Authorized users: {AUTHORIZED_USERS}")
    await dp.start_polling(bot)

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        logger.info("👋 Bot stopped.")
    except Exception as e:
        logger.error(f"Critical error: {e}")
