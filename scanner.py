import csv
import io
import json
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import requests
import yfinance as yf

logging.getLogger("yfinance").setLevel(logging.CRITICAL)

BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")
TEST_MODE = os.getenv("TEST_MODE", "false").lower() == "true" or "--test" in sys.argv

STATE_FILE = Path("sent_today.json")
CACHE_FILE = Path("symbols_cache.json")
UNIVERSE_TAG = "NIFTY500"

# Clean, liquid, actionable breakout filters
MIN_PRICE = 50.0
MAX_PRICE = 1000.0
MIN_PCT_CHANGE = 2.5
MAX_PCT_CHANGE = 9.0            # Already +10-15% bhaage hue circuit stocks ignore
MIN_VOL_RATIO = 1.5
MIN_AVG_DAILY_VOL = 300_000     # High liquidity (min 3 lakh shares/day avg)
MIN_DAILY_TURNOVER = 250_000_000  # Min Rs 25 Cr avg daily turnover (no junk/micro-caps)
BATCH_SIZE = 100

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept": "text/csv,text/plain,*/*",
}

# Dynamic Nifty 500 list (daily refreshed from official NSE)
NIFTY500_URLS = [
    "https://nsearchives.nseindia.com/content/indices/ind_nifty500list.csv",
    "https://www.niftyindices.com/IndexConstituent/ind_nifty500list.csv",
    "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv",
]


def now_ist():
    return datetime.now(ZoneInfo("Asia/Kolkata"))


def today_ist_str() -> str:
    return now_ist().strftime("%Y-%m-%d")


def parse_nse_csv(csv_text: str) -> list[str]:
    symbols = []
    reader = csv.DictReader(io.StringIO(csv_text))
    for row in reader:
        norm = {k.strip().upper(): (v or "").strip() for k, v in row.items() if k}
        sym = norm.get("SYMBOL", "")
        series = norm.get("SERIES", "EQ")
        if series and series.upper() != "EQ":
            continue
        if not sym or " " in sym or sym.upper().startswith("DUMMY"):
            continue
        symbols.append(f"{sym}.NS")
    return sorted(set(symbols))


def get_dynamic_symbols() -> list[str]:
    today = today_ist_str()
    cached_symbols = []

    if CACHE_FILE.exists():
        try:
            cache_data = json.loads(CACHE_FILE.read_text(encoding="utf-8"))
            cached_symbols = cache_data.get("symbols", [])
            if (
                cache_data.get("date") == today
                and cache_data.get("universe") == UNIVERSE_TAG
                and len(cached_symbols) >= 100
            ):
                return cached_symbols
        except Exception:
            pass

    for url in NIFTY500_URLS:
        try:
            resp = requests.get(url, headers=HEADERS, timeout=25)
            resp.raise_for_status()
            symbols = parse_nse_csv(resp.text)
            if len(symbols) >= 100:
                CACHE_FILE.write_text(
                    json.dumps(
                        {"date": today, "universe": UNIVERSE_TAG, "symbols": symbols}
                    ),
                    encoding="utf-8",
                )
                return symbols
        except Exception as e:
            print(f"Source failed ({url}): {e}")

    if cached_symbols:
        return cached_symbols

    raise RuntimeError("Could not fetch NSE symbol list.")


def load_sent_today() -> set[str]:
    today = today_ist_str()
    if STATE_FILE.exists():
        try:
            data = json.loads(STATE_FILE.read_text(encoding="utf-8"))
            if data.get("date") == today:
                return set(data.get("symbols", []))
        except Exception:
            pass
    return set()


def save_sent_today(symbols: set[str]):
    STATE_FILE.write_text(
        json.dumps({"date": today_ist_str(), "symbols": sorted(symbols)}, indent=2),
        encoding="utf-8",
    )


def get_market_progress() -> float:
    now = now_ist()
    market_open = now.replace(hour=9, minute=15, second=0, microsecond=0)
    elapsed_mins = (now - market_open).total_seconds() / 60
    return max(15.0, min(375.0, elapsed_mins)) / 375.0


def send_telegram(msg: str):
    if not BOT_TOKEN or not CHAT_ID:
        raise RuntimeError("Missing TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID")
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
    resp = requests.post(
        url,
        json={
            "chat_id": CHAT_ID,
            "text": msg,
            "parse_mode": "HTML",
            "disable_web_page_preview": True,
        },
        timeout=15,
    )
    resp.raise_for_status()


def scan_stocks():
    symbols = get_dynamic_symbols()
    progress = get_market_progress()
    sent_today = load_sent_today()
    hot_hits, all_movers = [], []

    for idx in range(0, len(symbols), BATCH_SIZE):
        batch = symbols[idx : idx + BATCH_SIZE]
        try:
            data = yf.download(
                batch,
                period="1mo",
                interval="1d",
                group_by="ticker",
                progress=False,
                threads=True,
            )
        except Exception:
            continue

        if data.empty:
            continue

        is_multi = isinstance(data.columns, pd.MultiIndex)
        available = set(data.columns.get_level_values(0)) if is_multi else {batch[0]}

        for sym in batch:
            if sym not in available:
                continue
            try:
                df = (data[sym] if is_multi else data).dropna(
                    subset=["Close", "High", "Volume"]
                )
                if len(df) < 10:
                    continue

                today_row = df.iloc[-1]
                prev_close = float(df.iloc[-2]["Close"])
                ltp = float(today_row["Close"])
                day_high = float(today_row["High"])
                if prev_close <= 0 or day_high <= 0:
                    continue

                if not (MIN_PRICE <= ltp <= MAX_PRICE):
                    continue

                avg_vol = float(df["Volume"].iloc[-21:-1].mean())
                avg_turnover = avg_vol * ltp
                if avg_vol < MIN_AVG_DAILY_VOL or avg_turnover < MIN_DAILY_TURNOVER:
                    continue

                pct_change = ((ltp - prev_close) / prev_close) * 100
                expected_vol = avg_vol * progress
                vol_ratio = (
                    float(today_row["Volume"]) / expected_vol if expected_vol > 0 else 0
                )
                near_high = (day_high - ltp) / day_high <= 0.015

                clean_sym = sym.replace(".NS", "")
                item = {
                    "symbol": clean_sym,
                    "ltp": ltp,
                    "pct": pct_change,
                    "vol_x": vol_ratio,
                    "turnover_cr": (float(today_row["Volume"]) * ltp) / 1e7,
                }
                all_movers.append(item)

                if (
                    MIN_PCT_CHANGE <= pct_change <= MAX_PCT_CHANGE
                    and vol_ratio >= MIN_VOL_RATIO
                    and near_high
                    and clean_sym not in sent_today
                ):
                    hot_hits.append(item)
            except Exception:
                continue

        time.sleep(0.3)

    # Sort by turnover + momentum so solid liquid leaders appear on top
    hot_hits.sort(key=lambda x: (x["pct"], x["turnover_cr"]), reverse=True)
    all_movers.sort(key=lambda x: x["pct"], reverse=True)
    return hot_hits, all_movers, len(symbols)


def format_list(title: str, stocks: list, total_scanned: int) -> str:
    lines = [
        f"{title}",
        f"<i>Scanned {total_scanned} Nifty 500 liquid stocks (₹25Cr+ avg turnover)</i>\n",
    ]
    for s in stocks[:10]:
        tv = f"https://www.tradingview.com/chart/?symbol=NSE:{s['symbol']}"
        sign = "+" if s["pct"] >= 0 else ""
        lines.append(
            f"• <b>{s['symbol']}</b> — ₹{s['ltp']:.2f} "
            f"(<b>{sign}{s['pct']:.2f}%</b> | {s['vol_x']:.1f}x Vol | ₹{s['turnover_cr']:.0f}Cr) "
            f"<a href='{tv}'>Chart</a>"
        )
    lines.append("\n⚡ Kite app pe live LTP aur GTT SL check kar le.")
    return "\n".join(lines)


if __name__ == "__main__":
    hot, all_movers, total = scan_stocks()

    if TEST_MODE:
        clean_test = [s for s in all_movers if s["pct"] <= MAX_PCT_CHANGE][:10]
        msg = format_list(
            "🧪 <b>TEST ALERT — Top Liquid Movers Under ₹1,000</b>",
            clean_test or all_movers[:10],
            total,
        )
        send_telegram(msg)
    elif hot:
        send_telegram(
            format_list("🔥 <b>HOT NSE STOCKS (Under ₹1,000)</b>", hot, total)
        )
        sent = load_sent_today()
        sent.update(s["symbol"] for s in hot[:10])
        save_sent_today(sent)
