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

MIN_PRICE = 50.0
MAX_PRICE = 1000.0
MIN_PCT_CHANGE = 2.5
MIN_VOL_RATIO = 1.5
MIN_AVG_DAILY_VOL = 50_000
MIN_DAILY_TURNOVER = 20_000_000
BATCH_SIZE = 150

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept": "text/csv,text/plain,*/*",
}

# Primary: All NSE EQ stocks | Backup: Nifty 500 if NSE archive temporarily blocks
NSE_EQUITY_URLS = [
    "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv",
    "https://archives.nseindia.com/content/equities/EQUITY_L.csv",
    "https://www.niftyindices.com/IndexConstituent/ind_nifty500list.csv",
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


def get_all_nse_symbols() -> list[str]:
    today = today_ist_str()
    cached_symbols = []

    if CACHE_FILE.exists():
        try:
            cache_data = json.loads(CACHE_FILE.read_text(encoding="utf-8"))
            cached_symbols = cache_data.get("symbols", [])
            if cache_data.get("date") == today and len(cached_symbols) >= 100:
                print(f"Using today's NSE list ({len(cached_symbols)} stocks).")
                return cached_symbols
        except Exception:
            pass

    for url in NSE_EQUITY_URLS:
        try:
            resp = requests.get(url, headers=HEADERS, timeout=25)
            resp.raise_for_status()
            symbols = parse_nse_csv(resp.text)
            if len(symbols) >= 100:
                CACHE_FILE.write_text(
                    json.dumps({"date": today, "symbols": symbols}),
                    encoding="utf-8",
                )
                print(f"Daily refresh done: {len(symbols)} stocks from {url}")
                return symbols
        except Exception as e:
            print(f"Source failed ({url}): {e}")

    if cached_symbols:
        print(f"Fallback to previous cache ({len(cached_symbols)} stocks).")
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


def scan_all_nse():
    symbols = get_all_nse_symbols()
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
                df = (data[sym] if is_multi else data).dropna(subset=["Close", "High", "Volume"])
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
                if avg_vol < MIN_AVG_DAILY_VOL or (avg_vol * ltp) < MIN_DAILY_TURNOVER:
                    continue

                pct_change = ((ltp - prev_close) / prev_close) * 100
                expected_vol = avg_vol * progress
                vol_ratio = float(today_row["Volume"]) / expected_vol if expected_vol > 0 else 0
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
                    pct_change >= MIN_PCT_CHANGE
                    and vol_ratio >= MIN_VOL_RATIO
                    and near_high
                    and clean_sym not in sent_today
                ):
                    hot_hits.append(item)
            except Exception:
                continue

        time.sleep(0.5)

    hot_hits.sort(key=lambda x: (x["pct"], x["vol_x"]), reverse=True)
    all_movers.sort(key=lambda x: x["pct"], reverse=True)
    return hot_hits, all_movers, len(symbols)


def format_list(title: str, stocks: list, total_scanned: int) -> str:
    lines = [
        f"{title}",
        f"<i>Scanned {total_scanned} NSE EQ stocks (daily refreshed)</i>\n",
    ]
    for s in stocks[:12]:
        tv = f"https://www.tradingview.com/chart/?symbol=NSE:{s['symbol']}"
        sign = "+" if s["pct"] >= 0 else ""
        lines.append(
            f"• <b>{s['symbol']}</b> — ₹{s['ltp']:.2f} "
            f"(<b>{sign}{s['pct']:.2f}%</b> | {s['vol_x']:.1f}x Vol | ₹{s['turnover_cr']:.1f}Cr) "
            f"<a href='{tv}'>Chart</a>"
        )
    lines.append("\n⚡ Kite app pe live LTP aur GTT SL check kar le.")
    return "\n".join(lines)


if __name__ == "__main__":
    hot, all_movers, total = scan_all_nse()

    if TEST_MODE:
        if all_movers:
            msg = format_list("🧪 <b>TEST ALERT — Top Movers Under ₹1,000</b>", all_movers[:10], total)
        else:
            msg = f"🧪 <b>Bot Connected!</b> Scanned {total} stocks (no movers matched right now)."
        send_telegram(msg)
        print("Test alert sent successfully!")
    elif hot:
        send_telegram(format_list("🔥 <b>HOT NSE STOCKS (Under ₹1,000)</b>", hot, total))
        sent = load_sent_today()
        sent.update(s["symbol"] for s in hot[:12])
        save_sent_today(sent)
        print(f"Sent alert for {len(hot[:12])} hot stocks.")
    else:
        print(f"Scanned {total} stocks. No new hot breakouts right now.")
