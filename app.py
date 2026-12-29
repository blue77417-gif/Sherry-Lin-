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

st.set_page_config(page_title="四階段定位｜線＋財＋數據", layout="wide")

CN = {
    "2049": "上銀",
    "2330": "台積電",
    "2368": "金像電",
    "2454": "聯發科",
    "3008": "大立光",
    "4919": "新唐",
    "6227": "茂綸",
    "6446": "藥華藥",
    "7765": "中華資安",
}

STAGE_META = {
    1: ("① 初升段", "需求來了，供給不足，本益比先拉", "#2dd4bf", "rgba(45,212,191,0.12)", "rgba(45,212,191,0.26)"),
    2: ("② 主升段", "供給小量增加，EPS開始增長，本益比維持在高檔往上推", "#fb7185", "rgba(251,113,133,0.12)", "rgba(251,113,133,0.26)"),
    3: ("③ 末升段", "供給大量出爐，EPS跳升，本益比下滑", "#60a5fa", "rgba(96,165,250,0.12)", "rgba(96,165,250,0.26)"),
    4: ("④ 空頭", "供需已經平衡，獲利持平或下滑，本益比繼續下滑", "#a78bfa", "rgba(167,139,250,0.12)", "rgba(167,139,250,0.26)"),
}

# (B情境價, A基準價, C情境價, 現況起始日, 目前所在階段, 位置, 還缺, 看點)
SCENES = {
    "2368": (725.0, 587.0, 325.0, "2026-05-01", 3, "末升段前段（本益比從 57 掉到 17）", "拉貨不放緩的證明", "Q4 毛利率能否守住 38%～39.2%"),
    "3008": (5200.0, 3845.0, 2430.0, "2026-01-01", 1, "初升段（估值拉回，題材先動）", "CPO 營收進來、本業毛利率止跌", "FA 產能開出進度（2027 Q2 底）"),
    "4919": (131.0, 117.5, 87.0, "2026-01-01", 1, "初升段觀察", "營收與毛利率同步回升", "庫存去化與法人買盤"),
    "6227": (135.0, 96.0, 74.0, "2026-01-01", 3, "末升段（量增為主，本益比 18.6→6.9）", "賺的錢沒收回來、現金流轉正", "Q4 毛利率能否回到 9% 以上"),
    "7765": (775.0, 675.0, 304.0, "2025-09-01", 1, "初升段（本益比急拉，約 58 倍）", "獲利與單季 EPS 正式跟上", "Q4 EPS 與在手專案入帳"),
}

MA_PERIODS = [13, 34, 55, 65, 144, 233, 260, 377]
MA_COLORS = {
    13: "#ef4444",
    34: "#f472b6",
    55: "#3b82f6",
    65: "#eab308",
    144: "#22c55e",
    233: "#fb923c",
    260: "#c2410c",
    377: "#a16207",
}

FINMIND_TOKEN = st.secrets.get("FINMIND_TOKEN", "") if hasattr(st, "secrets") else ""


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
        if FINMIND_TOKEN:
            params["token"] = FINMIND_TOKEN
        resp = requests.get("https://api.finmindtrade.com/api/v4/data", params=params, timeout=12)
        return pd.DataFrame(resp.json().get("data", []))
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=600, show_spinner=False)
def load_price(code: str, fetch_dt: str):
    close_full, src = pd.Series(dtype=float), ""
    for suffix in [".TW", ".TWO"]:
        try:
            hist = yf.Ticker(code + suffix).history(start=fetch_dt, auto_adjust=True)["Close"].dropna()
            hist.index = to_naive(hist.index)
            hist = hist[~hist.index.duplicated(keep="last")].sort_index()
            if len(hist) >= 2:
                close_full, src = hist, suffix
                break
        except Exception:
            pass
    if close_full.empty:
        px = fm_get(code, "TaiwanStockPrice", fetch_dt)
        if not px.empty and {"date", "close"} <= set(px.columns):
            px = px.sort_values("date")
            close_full = pd.Series(
                pd.to_numeric(px["close"], errors="coerce").values,
                index=to_naive(px["date"]),
            ).dropna()
            close_full = close_full[~close_full.index.duplicated(keep="last")].sort_index()
            src = "FinMind"
    if close_full.empty:
        close_full = pd.Series(np.linspace(80, 120, 120), index=pd.date_range(fetch_dt, periods=120, freq="B"))
        src = "備援線"
    return close_full, src


def nearest_ma_label(price_val: float, ma_row: dict) -> str:
    if not ma_row:
        return ""
    best_p = min(MA_PERIODS, key=lambda p: abs(price_val - ma_row[p]) / max(price_val, 1.0))
    rel = "上" if price_val >= ma_row[best_p] else "下"
    return f"{best_p}MA{rel}"


def scale_in_band(arr, lo, hi, ymin=18.0, ymax=84.0):
    arr = np.asarray(arr, dtype=float)
    span = (hi - lo) if hi != lo else 1.0
    return ymin + (ymax - ymin) * np.clip((arr - lo) / span, -0.05, 1.05)


if "zoom_stage" not in st.session_state:
    st.session_state.zoom_stage = 0

c1, c2, c3, c4 = st.columns([1.8, 1.5, 1.4, 1.0])
raw_code = c1.text_input("代號", value="3008", label_visibility="collapsed")
custom_start = c2.text_input("起始日", value="", placeholder="現況起始日（留空預設）", label_visibility="collapsed")
stage_override = c3.selectbox(
    "目前階段",
    options=[0, 1, 2, 3, 4],
    format_func=lambda x: "預設階段" if x == 0 else STAGE_META[x][0],
    label_visibility="collapsed",
)
st.button("更新", use_container_width=True)

show_ma_all = st.checkbox("顯示全部 8 條均線（13/34/55/65/144/233/260/377）", value=True)

code = raw_code.strip().upper().replace(".TW", "").replace(".TWO", "") or "3008"
scene = SCENES.get(code)
start_dt = custom_start.strip() or (scene[3] if scene else "2026-01-01")
fetch_dt = (pd.to_datetime(start_dt, errors="coerce") - pd.DateOffset(months=60)).strftime("%Y-%m-%d")

close_full, src = load_price(code, fetch_dt)
ma_full = {p: close_full.rolling(p, min_periods=1).mean() for p in MA_PERIODS}

cur_start = pd.to_datetime(start_dt, errors="coerce").normalize()
close_cur = close_full[close_full.index >= cur_start]
close_hist = close_full[close_full.index < cur_start]
if len(close_cur) < 2:
    close_cur = close_full.tail(120)
if len(close_hist) < 12:
    close_hist = close_full.iloc[: max(1, len(close_full) - len(close_cur))]

name
