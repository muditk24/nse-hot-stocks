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

# 1-Week Swing Momentum Criteria
MIN_PRICE = 50.0
MAX_PRICE = 1000.0
MIN_PCT_CHANGE = 2.0
MAX_PCT_CHANGE = 8.5            # Avoid already-exhausted / upper-circuit moves
MIN_VOL_RATIO = 1.5
MIN_RSI = 55.0                  # Momentum building
MAX_RSI = 72.0                  # Not overbought yet (room to run for 1 week)
MIN_AVG_DAILY_VOL = 300_000
MIN_DAILY_TURNOVER = 250_000_000  # Min Rs 25 Cr avg daily turnover
BATCH_SIZE = 100

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept": "text/csv,text/plain,*/*",
}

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
    resp.raise_
