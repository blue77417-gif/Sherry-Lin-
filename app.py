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
stock_name = CN.get(code, code)
scene = SCENES.get(code)
start_dt = custom_start.strip() or (scene[3] if scene else "2026-01-01")
start_ts = pd.to_datetime(start_dt, errors="coerce")
if pd.isna(start_ts):
    start_ts = pd.Timestamp("2026-01-01")
fetch_dt = (start_ts - pd.DateOffset(months=60)).strftime("%Y-%m-%d")

close_full, src = load_price(code, fetch_dt)
ma_full = {p: close_full.rolling(p, min_periods=1).mean() for p in MA_PERIODS}

cur_start = start_ts.normalize()
close_cur = close_full[close_full.index >= cur_start]
close_hist = close_full[close_full.index < cur_start]
if len(close_cur) < 2:
    close_cur = close_full.tail(120)
if len(close_hist) < 12:
    close_hist = close_full.iloc[: max(1, len(close_full) - len(close_cur))]

cur_vals = close_cur.values.astype(float)
cur_dates = close_cur.index
now_p = float(cur_vals[-1])
now_d = cur_dates[-1].strftime("%y/%m/%d")
stage = int(stage_override) if stage_override in (1, 2, 3, 4) else (int(scene[4]) if scene else 1)

eps_s = pd.Series(dtype=float)
fin = fm_get(code, "TaiwanStockFinancialStatements", fetch_dt)
if not fin.empty and {"date", "type", "value"} <= set(fin.columns):
    fin_c = fin.copy()
    fin_c["dt"] = pd.to_datetime(fin_c["date"], errors="coerce")
    fin_c["value"] = pd.to_numeric(fin_c["value"], errors="coerce")
    fin_c = fin_c.dropna(subset=["dt", "value"])
    tbl = fin_c.sort_values("dt").pivot_table(index="dt", columns="type", values="value", aggfunc="last")
    if "EPS" in tbl.columns:
        eps_s = tbl["EPS"].rolling(4).sum().dropna()
        eps_s.index = to_naive(eps_s.index)

pe_s = pd.Series(dtype=float)
per = fm_get(code, "TaiwanStockPER", start_ts.strftime("%Y-%m-%d"))
if not per.empty and {"date", "PER"} <= set(per.columns):
    per_c = per.copy()
    per_c["dt"] = pd.to_datetime(per_c["date"], errors="coerce")
    per_c["PER"] = pd.to_numeric(per_c["PER"], errors="coerce")
    per_c = per_c.dropna(subset=["dt", "PER"])
    per_c = per_c[per_c["PER"] > 0].sort_values("dt")
    if not per_c.empty:
        pe_s = per_c.groupby(per_c["dt"].dt.to_period("M").dt.to_timestamp())["PER"].last()
        pe_s.index = to_naive(pe_s.index)

other_stages = [s for s in (1, 2, 3, 4) if s != stage]
hist_splits = np.array_split(close_hist, 3) if len(close_hist) >= 3 else [close_hist, close_hist, close_hist]
stage_data = {stage: close_cur}
for st_id, seg in zip(other_stages, hist_splits):
    stage_data[st_id] = seg

eps_now_txt = f"{float(eps_s.iloc[-1]):.1f} 元" if len(eps_s) else "無資料"
pe_now_txt = f"{float(pe_s.iloc[-1]):.1f} 倍" if len(pe_s) else "無資料"

zoom_stage = int(st.session_state.zoom_stage)
zoom_label = "全部四階段縮圖" if zoom_stage == 0 else f"放大：{STAGE_META[zoom_stage][0]}"

st.markdown(
    f"### {code} {stock_name} `[{src}]` · 目前在 **{STAGE_META[stage][0]}**（{now_d} → **{now_p:.0f} 元**）"
    f"｜檢視：**{zoom_label}**｜EPS **{eps_now_txt}**｜本益比 **{pe_now_txt}**"
)

z_cols = st.columns(5)
if z_cols[0].button("全部總覽", use_container_width=True, type="primary" if zoom_stage == 0 else "secondary"):
    st.session_state.zoom_stage = 0
    st.rerun()
for st_id in range(1, 5):
    if z_cols[st_id].button(f"放大 {STAGE_META[st_id][0]}", use_container_width=True, type="primary" if zoom_stage == st_id else "secondary"):
        st.session_state.zoom_stage = st_id
        st.rerun()

hdr_cols = st.columns(4)
summary_rows = []
for st_id in range(1, 5):
    title, desc, accent, _, _ = STAGE_META[st_id]
    seg = stage_data[st_id]
    s_vals = seg.values.astype(float)
    s_dates = seg.index
    hi_i, lo_i = int(np.argmax(s_vals)), int(np.argmin(s_vals))
    hi_v, lo_v = float(s_vals[hi_i]), float(s_vals[lo_i])
    hi_d, lo_d = s_dates[hi_i].strftime("%y/%m/%d"), s_dates[lo_i].strftime("%y/%m/%d")
    rng = f"{s_dates[0].strftime('%y/%m')}～{s_dates[-1].strftime('%y/%m')}"

    hi_ma = {p: float(ma_full[p].reindex(s_dates).ffill().iloc[hi_i]) for p in MA_PERIODS}
    lo_ma = {p: float(ma_full[p].reindex(s_dates).ffill().iloc[lo_i]) for p in MA_PERIODS}
    hi_tag = nearest_ma_label(hi_v, hi_ma)
    lo_tag = nearest_ma_label(lo_v, lo_ma)

    end_ma = {p: float(ma_full[p].reindex(s_dates).ffill().iloc[-1]) for p in MA_PERIODS}
    above_cnt = sum(1 for p in MA_PERIODS if float(s_vals[-1]) >= end_ma[p])

    is_cur = st_id == stage
    is_zoom = st_id == zoom_stage
    border_css = f"2px solid {accent}" if (is_cur or is_zoom) else "1px solid #1e293b"
    bg_css = "#172554" if is_cur else "#0f172a"
    badge_html = (
        f"<span style='background:{accent};color:#090f1d;padding:1px 6px;"
        f"border-radius:999px;font-size:10px;font-weight:800;margin-left:4px;'>目前所在</span>"
        if is_cur
        else "<span style='color:#64748b;font-size:10px;margin-left:4px;'>過去</span>"
    )
    hdr_cols[st_id - 1].markdown(
        f"<div style='border-top:4px solid {accent};border:{border_css};padding:6px 8px;"
        f"background:{bg_css};border-radius:6px;min-height:126px;'>"
        f"<div style='color:{accent};font-weight:700;font-size:13px;'>{title}{badge_html}</div>"
        f"<div style='color:#cbd5e1;font-size:10px;margin:2px 0;'>{desc}</div>"
        f"<div style='color:#f8fafc;font-size:10.5px;line-height:1.4;'>"
        f"{rng} · 站上 {above_cnt}/8 MA<br>"
        f"▲ {hi_v:.0f} ({hi_d}·{hi_tag})<br>"
        f"▼ {lo_v:.0f} ({lo_d}·{lo_tag})"
        f"</div></div>",
        unsafe_allow_html=True,
    )
    summary_rows.append({
        "階段": f"★ {title}" if is_cur else title,
        "角色": "目前所在" if is_cur else "過去真實走勢",
        "期間": rng,
        "高點": f"▲ {hi_v:.0f} ({hi_d}·{hi_tag})",
        "低點": f"▼ {lo_v:.0f} ({lo_d}·{lo_tag})",
        "均線配合": f"站上 {above_cnt}/8 條",
    })

fig = go.Figure()

if zoom_stage in (1, 2, 3, 4):
    z_title, z_desc, z_accent, _, z_fill = STAGE_META[zoom_stage]
    seg = stage_data[zoom_stage
