from concurrent.futures import ThreadPoolExecutor, as_completed
import logging
import os
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import streamlit as st
import yfinance as yf
from matplotlib import font_manager as fm

logging.getLogger("yfinance").setLevel(logging.CRITICAL)
warnings.filterwarnings("ignore")

st.set_page_config(page_title="即時 Stage 1 掃描", layout="wide")

MA_PERIODS = [13, 34, 55, 65, 144, 233, 260, 377]
CN = {
    "2049": "上銀", "2330": "台積電", "2368": "金像電", "2454": "聯發科",
    "3008": "大立光", "4919": "新唐", "6227": "茂綸", "6263": "普萊德",
    "6446": "藥華藥", "6690": "安碁資訊", "7765": "中華資安", "7767": "仁大資訊",
}
FINMIND_TOKEN = st.secrets.get("FINMIND_TOKEN", "") if hasattr(st, "secrets") else ""


def to_naive(idx):
    dt = pd.to_datetime(idx, errors="coerce")
    if getattr(dt, "tz", None) is not None:
        dt = dt.tz_convert("Asia/Taipei").tz_localize(None)
    return dt.normalize()


@st.cache_data(ttl=600, show_spinner=False)
def fm_get(code: str, dataset: str, start: str) -> pd.DataFrame:
    try:
        params = {"dataset": dataset, "data_id": code, "start_date": start}
        if FINMIND_TOKEN:
            params["token"] = FINMIND_TOKEN
        r = requests.get("https://api.finmindtrade.com/api/v4/data", params=params, timeout=12)
        if not r.ok:
            return pd.DataFrame()
        rows = (r.json() or {}).get("data") or []
        return pd.DataFrame(rows) if rows else pd.DataFrame()
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=86400, show_spinner=False)
def load_pool(include_etf: bool = False) -> tuple[dict[str, dict], str]:
    params = {"dataset": "TaiwanStockInfo"}
    if FINMIND_TOKEN:
        params["token"] = FINMIND_TOKEN
    status = "OK"
    rows = []
    try:
        r = requests.get("https://api.finmindtrade.com/api/v4/data", params=params, timeout=25)
        if not r.ok:
            status = f"HTTP {r.status_code}"
        else:
            payload = r.json() or {}
            rows = payload.get("data") or []
            if not rows:
                status = f"空清單 ({payload.get('msg', 'no data')})"
    except Exception as e:
        status = f"例外: {e}"

    pool = {}
    for item in rows:
        if not isinstance(item, dict):
            continue
        sid = str(item.get("stock_id", "")).strip().upper()
        name = str(item.get("stock_name", "")).strip()
        raw_t = str(item.get("type", "")).strip().upper()
        if raw_t in ("TWSE", "上市"):
            mkt, sfx, mkt_zh = "TWSE", ".TW", "上市"
        elif raw_t in ("TPEX", "上櫃"):
            mkt, sfx, mkt_zh = "TPEX", ".TWO", "上櫃"
        else:
            continue
        if not sid or not name:
            continue
        is_4d = sid.isdigit() and len(sid) == 4 and not sid.startswith("00")
        is_etf = include_etf and sid.startswith("00")
        if is_4d or is_etf:
            pool[sid] = {"name": name, "market": mkt, "market_zh": mkt_zh, "suffix": sfx}

    if not pool:
        for sid, name in CN.items():
            pool[sid] = {"name": name, "market": "TWSE", "market_zh": "上市", "suffix": ".TW"}
        return pool, f"退回備援清單 ({status})"
    return pool, f"完整清單 ({len(pool)} 檔)"


@st.cache_data(ttl=600, show_spinner=False)
def load_close(code: str, start_dt: str, pref_sfx: str = ""):
    order = [pref_sfx] if pref_sfx in (".TW", ".TWO") else []
    for s in (".TW", ".TWO"):
        if s not in order:
            order.append(s)
    for sfx in order:
        try:
            df = yf.Ticker(code + sfx).history(start=start_dt, auto_adjust=True)
            if isinstance(df, pd.DataFrame) and not df.empty and "Close" in df:
                s = df["Close"].dropna()
                s.index = to_naive(s.index)
                s = s[~s.index.duplicated(keep="last")].sort_index()
                if len(s) >= 2:
                    return s, sfx
        except Exception:
            pass
    px = fm_get(code, "TaiwanStockPrice", start_dt)
    if not px.empty and {"date", "close"} <= set(px.columns):
        s = pd.Series(pd.to_numeric(px["close"], errors="coerce").values, index=to_naive(px["date"])).dropna()
        s = s[~s.index.duplicated(keep="last")].sort_index()
        if len(s) >= 2:
            return s, "FinMind"
    return pd.Series(dtype=float), ""


@st.cache_data(ttl=300, show_spinner=False)
def rt_flow(code: str, pref_sfx: str = ""):
    for sfx in ([pref_sfx] if pref_sfx in (".TW", ".TWO") else [".TW", ".TWO"]):
        try:
            df = yf.Ticker(code + sfx).history(period="1d", interval="5m").dropna()
            if len(df) < 10:
                continue
            tp = (df["High"] + df["Low"] + df["Close"]) / 3.0
            inflow = tp >= tp.shift(1).bfill()
            mf = tp * df["Volume"]
            pos, neg = mf[inflow].sum(), mf[~inflow].sum()
            tot = pos + neg if (pos + neg) != 0 else 1e-6
            return float((pos - neg) / 1e6), float(pos / tot * 100.0)
        except Exception:
            pass
    return None, None


@st.cache_data(ttl=300, show_spinner=False)
def rt_vol_ratio(code: str, pref_sfx: str = "", win: int = 20):
    for sfx in ([pref_sfx] if pref_sfx in (".TW", ".TWO") else [".TW", ".TWO"]):
        try:
            t = yf.Ticker(code + sfx)
            vols = t.history(period="3mo", interval="1d")["Volume"].dropna()
            if len(vols) <= win + 1:
                continue
            ma = vols.iloc[-(win + 1):-1].mean()
            last_v = vols.iloc[-1]
