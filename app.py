import logging
import warnings

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
import yfinance as yf

logging.getLogger("yfinance").setLevel(logging.CRITICAL)
warnings.filterwarnings("ignore")
st.set_page_config(page_title="四階段定位｜8條MA", layout="wide")

CN = {
    "2049": "上銀", "2330": "台積電", "2368": "金像電", "2454": "聯發科",
    "3008": "大立光", "4919": "新唐", "6227": "茂綸", "6446": "藥華藥", "7765": "中華資安",
}

STAGE_META = {
    1: ("① 初升段", "本益比先拉", "#2dd4bf", "rgba(45,212,191,0.12)", "rgba(45,212,191,0.26)"),
    2: ("② 主升段", "EPS 推升", "#fb7185", "rgba(251,113,133,0.12)", "rgba(251,113,133,0.26)"),
    3: ("③ 末升段", "高檔消化", "#60a5fa", "rgba(96,165,250,0.12)", "rgba(96,165,250,0.26)"),
    4: ("④ 空頭", "供需再平衡", "#a78bfa", "rgba(167,139,250,0.12)", "rgba(167,139,250,0.26)"),
}

SCENES = {
    "2368": (725.0, 587.0, 325.0, "2026-05-01", 3, "末升段前段", "拉貨不放緩證明", "Q4 毛利率守 38%"),
    "3008": (5200.0, 3845.0, 2430.0, "2026-01-01", 1, "初升段", "CPO 營收與毛利止跌", "FA 產能開出"),
    "4919": (131.0, 117.5, 87.0, "2026-01-01", 1, "初升段觀察", "營收毛利回升", "庫存去化"),
    "6227": (135.0, 96.0, 74.0, "2026-01-01", 3, "末升段", "現金流轉正", "Q4 毛利率回 9%"),
    "7765": (775.0, 675.0, 304.0, "2025-09-01", 1, "初升段", "單季 EPS 跟上", "在手專案入帳"),
}

MA_PERIODS = [13, 34, 55, 65, 144, 233, 260, 377]
MA_COLORS = {
    13: "#ff4d4f",
    34: "#ff7eb6",
    55: "#38bdf8",
    65: "#fde047",
    144: "#4ade80",
    233: "#fb923c",
    260: "#f97316",
    377: "#d97706",
}

TOKEN = st.secrets.get("FINMIND_TOKEN", "") if hasattr(st, "secrets") else ""


def to_naive(idx) -> pd.DatetimeIndex:
    dt = pd.to_datetime(idx, errors="coerce")
    if isinstance(dt, pd.Series):
        if dt.dt.tz is not None:
            dt = dt.dt.tz_convert("Asia/Taipei").dt.tz_localize(None)
        return pd.DatetimeIndex(dt.dt.normalize())
    if getattr(dt, "tz", None) is not None:
        dt = dt.tz_convert("Asia/Taipei").tz_localize(None)
    return pd.DatetimeIndex(dt).normalize()


@st.cache_data(ttl=600, show_spinner=False)
def fm_get(code: str, dataset: str, start: str) -> pd.DataFrame:
    try:
        params = {"dataset": dataset, "data_id": code, "start_date": start}
        if TOKEN:
            params["token"] = TOKEN
        resp = requests.get("https://api.finmindtrade.com/api/v4/data", params=params, timeout=10)
        return pd.DataFrame(resp.json().get("data", []))
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=600, show_spinner=False)
def load_price(code: str, fetch_dt: str):
    for sfx in [".TW", ".TWO"]:
        try:
            hist = yf.Ticker(code + sfx).history(start=fetch_dt, auto_adjust=True)["Close"].dropna()
            hist.index = to_naive(hist.index)
            hist = hist[~hist.index.duplicated(keep="last")].sort_index()
            if len(hist) >= 5:
                return hist, sfx
        except Exception:
            pass
    px = fm_get(code, "TaiwanStockPrice", fetch_dt)
    if not px.empty and {"date", "close"} <= set(px.columns):
        px = px.sort_values("date")
        s = pd.Series(pd.to_numeric(px["close"], errors="coerce").values, index=to_naive(px["date"])).dropna()
        s = s[~s.index.duplicated(keep="last")].sort_index()
        if len(s) >= 5:
            return s, "FinMind"
    idx = pd.date_range(fetch_dt, periods=240, freq="B")
    vals = np.linspace(2500, 3845, 240) + np.sin(np.linspace(0, 14, 240)) * 220
    return pd.Series(vals, index=idx), "備援"


def near_ma(val: float, row: dict) -> str:
    p = min(MA_PERIODS, key=lambda k: abs(val - row[k]) / max(val, 1.0))
    return f"{p}MA{'上' if val >= row[p] else '下'}"


def norm_y(arr, lo, hi, a=18.0, b=84.0):
    arr = np.asarray(arr, dtype=float)
    span = (hi - lo) if (np.isfinite(hi) and np.isfinite(lo) and hi != lo) else 1.0
    return a + (b - a) * np.clip((arr - lo) / span, -0.05, 1.05)


st.session_state.setdefault("zoom_stage", 0)

c1, c2, c3, c4 = st.columns([1.8, 1.5, 1.4, 1.0])
raw_code = c1.text_input("代號", value="3008", label_visibility="collapsed")
custom_start = c2.text_input("起始日", value="", placeholder="現況起始日", label_visibility="collapsed")
stage_override = c3.selectbox(
    "階段", [0, 1, 2, 3, 4],
    format_func=lambda x: "預設階段" if x == 0 else STAGE_META[x][0],
    label_visibility="collapsed",
)
c4.button("更新", use_container_width=True)

ma_cols_ctrl = st.columns([1.4, 1.2, 1.2])
show_ma = ma_cols_ctrl[0].checkbox("顯示全部 8 條 MA", value=True)
show_short_ma = ma_cols_ctrl[1].checkbox("短中均線 (13/34/55/65)", value=True)
show_long_ma = ma_cols_ctrl[2].checkbox("長天均線 (144/233/260/377)", value=True)

active_mas = []
if show_ma:
    if show_short_ma:
        active_mas.extend([13, 34, 55, 65])
    if show_long_ma:
        active_mas.extend([144, 233, 260, 377])

code = raw_code.strip().upper().replace(".TW", "").replace(".TWO", "") or "3008"
stock_name = CN.get(code, code)
scene = SCENES.get
