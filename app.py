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

st.set_page_config(page_title="股票四階段｜線＋財＋數據", layout="wide")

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
    1: ("① 初升段", "本益比先拉", "#2dd4bf", "rgba(45,212,191,0.10)", "rgba(45,212,191,0.22)"),
    2: ("② 主升段", "EPS 推升", "#fb7185", "rgba(251,113,133,0.10)", "rgba(251,113,133,0.22)"),
    3: ("③ 末升段", "高檔消化", "#60a5fa", "rgba(96,165,250,0.10)", "rgba(96,165,250,0.22)"),
    4: ("④ 空頭", "供需再平衡", "#a78bfa", "rgba(167,139,250,0.10)", "rgba(167,139,250,0.22)"),
}

# (B情境價, A基準價, C情境價, 預設起始日, 預設欄位)
SCENES = {
    "2368": (725.0, 587.0, 325.0, "2026-05-01", 3),
    "3008": (5200.0, 3845.0, 2430.0, "2026-01-01", 1),
    "4919": (131.0, 117.5, 87.0, "2026-01-01", 1),
    "6227": (135.0, 96.0, 74.0, "2026-01-01", 3),
    "7765": (775.0, 675.0, 304.0, "2025-09-01", 1),
}

MA_PERIODS = [13, 34, 55, 65, 144, 233, 260, 377]
FINMIND_TOKEN = st.secrets.get("FINMIND_TOKEN", "") if hasattr(st, "secrets") else ""


def to_naive(idx):
    dt = pd.to_datetime(idx)
    if getattr(dt, "tz", None) is not None:
        dt = dt.tz_convert("Asia/Taipei").tz_localize(None)
    return dt.normalize()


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
def load_price(code: str, start_dt: str, fetch_dt: str):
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
            close_full = pd.Series(px["close"].astype(float).values, index=to_naive(px["date"])).dropna()
            close_full = close_full[~close_full.index.duplicated(keep="last")].sort_index()
            src = "FinMind"
    if close_full.empty:
        close_full = pd.Series(np.linspace(80, 120, 120), index=pd.date_range(start_dt, periods=120, freq="B"))
        src = "備援線"
    return close_full, src


with st.form("dashboard_form"):
    c1, c2, c3, c4 = st.columns([2, 1.5, 1.4, 1])
    raw_code = c1.text_input("股票代號", value="2368")
    custom_start = c2.text_input("現況起始日（留空用預設）", value="")
    stage_override = c3.selectbox(
        "所在欄位",
        options=[0, 1, 2, 3, 4],
        format_func=lambda x: "預設" if x == 0 else f"第 {x} 欄",
        index=0,
    )
    submitted = c4.form_submit_button("開始分析")

show_ma = st.checkbox("疊加 65 / 260 均線（預設只看股價與情境）", value=False)

code = raw_code.strip().upper().replace(".TW", "").replace(".TWO", "") or "2368"
scene = SCENES.get(code)
start_dt = custom_start.strip() or (scene[3] if scene else "2026-01-01")
fetch_dt = (pd.to_datetime(start_dt) - pd.DateOffset(months=36)).strftime("%Y-%m-%d")

close_full, src = load_price(code, start_dt, fetch_dt)
close = close_full[close_full.index >= pd.to_datetime(start_dt).normalize()]
if len(close) < 2:
    close = close_full

name = CN.get(code, code)
c_vals = close.values.astype(float)
dates_idx = close.index
now_p = float(c_vals[-1])
now_d = dates_idx[-1].strftime("%y/%m/%d")
peak_i, trough_i = int(np.argmax(c_vals)), int(np.argmin(c_vals))
peak_p, trough_p = float(c_vals[peak_i]), float(c_vals[trough_i])
peak_d, trough_d = dates_idx[peak_i].strftime("%y/%m/%d"), dates_idx[trough_i].strftime("%y/%m/%d")
drawdown = (peak_p - now_p) / peak_p if peak_p > 0 else 0.0

stage = int(stage_override) if stage_override in (1, 2, 3, 4) else (int(scene[4]) if scene else 1)

# --- 主圖：只畫真實現況線 + 情境，其餘三欄乾淨留白 ---
fig = go.Figure()

for st_id in range(1, 5):
    title, sub, accent, fill, fill_act = STAGE_META[st_id]
    x0, x1 = st_id - 1, st_id
    is_cur = st_id == stage
    fig.add_vrect(x0=x0, x1=x1, fillcolor=fill_act if is_cur else fill, layer="below", line_width=0)
    if x0 > 0:
        fig.add_vline(x=x0, line_width=1, line_color="#334155")
    tag_cur = " · 現況" if is_cur else ""
    fig.add_annotation(
        x=x0 + 0.5, y=1.06, text=f"<b>{title}{tag_cur}</b><br><span style='font-size:11px;color:#cbd5e1'>{sub}</span>",
        showarrow=False, font=dict(color=accent, size=12),
    )

# 目前段落：真實收盤價縮放在該欄 0.16~0.76
i_cur = stage - 1
x_cur = np.linspace(i_cur + 0.08, i_cur + 0.72, len(c_vals))
span = (peak_p - trough_p) if peak_p != trough_p else 1.0
y_cur = 0.18 + 0.54 * ((c_vals - trough_p) / span)

fig.add_trace(
    go.Scatter(
        x=x_cur, y=y_cur, mode="lines", name="股價",
        line=dict(color="#facc15", width=2.6),
        customdata=[d.strftime("%Y-%m-%d") for d in dates_idx],
        hovertemplate="%{customdata} → %{y:.2f}<extra></extra>",
    )
)

if show_ma:
    for p, col in [(65, "#eab308"), (260, "#c2410c")]:
        m_v = close_full.rolling(p, min_periods=1).mean().reindex(dates_idx).ffill().values
        y_m = 0.18 + 0.54 * np.clip((m_v - trough_p) / span, 0.0, 1.0)
        fig.add_trace(go.Scatter(x=x_cur, y=y_m, mode="lines", name=f"{p}MA", line=dict(color=col, width=1.2, dash="dot")))

# 高低點與現況點（不疊文字框）
fig.add_trace(go.Scatter(
    x=[x_cur[peak_i], x_cur[trough_i], x_cur[-1]],
    y=[y_cur[peak_i], y_cur[trough_i], y_cur[-1]],
    mode="markers+text",
    name="關鍵點",
    marker=dict(size=9, color=["#fb7185", "#34d399", "#ffffff"]),
    text=[f"▲ {peak_p:.0f} ({peak_d})", f"▼ {trough_p:.0f} ({trough_d})", f"→ {now_p:.0f}"],
    textposition=["top center", "bottom center", "top right"],
    textfont=dict(color="#f8fafc", size=10),
))

# B / A / C 情境線（往右延伸到該欄尾端）
b_px, a_px, c_px = scene[:3] if scene else (now_p * 1.15, now_p, max(trough_p, now_p * 0.75))
b_pct, c_pct = (b_px / now_p - 1) * 100, (c_px / now_p - 1) * 100
x_f = [float(x_cur[-1]), min(3.92, float(x_cur[-1]) + 0.45)]
y0 = float(y_cur[-1])

for y_end, col, dash, lbl in [
    (np.clip(y0 + 0.22, 0.45, 0.86), "#fb7185", "solid", f"B ▲ {b_px:.0f} ({b_pct:+.0f}%)"),
    (np.clip(y0, 0.25, 0.75), "#e2e8f0", "dash", f"A ─ {a_px:.0f}"),
    (np.clip(y0 - 0.16, 0.08, 0.45), "#34d399", "solid", f"C ▼ {c_px:.0f} ({c_pct:+.0f}%)"),
]:
    fig.add_trace(go.Scatter(x=x_f, y=[y0, y_end], mode="lines+text", showlegend=False,
                             line=dict(color=col, width=2.2, dash=dash),
                             text=["", lbl], textposition="middle right", textfont=dict(color=col, size=10)))

fig.update_layout(
    title=f"{code} {name} [{src}]  現況 {now_d} → {now_p:.0f}",
    paper_bgcolor="#090f1d", plot_bgcolor="#090f1d", font=dict(color="#e2e8f0"),
    height=480, margin=dict(l=15, r=15, t=75, b=25),
    xaxis=dict(range=[0, 4], showgrid=False, tickvals=[0.5, 1.5, 2.5, 3.5],
               ticktext=[STAGE_META[k][0] for k in range(1, 5)]),
    yaxis=dict(range=[0.0, 1.15], showticklabels=False, showgrid=False),
    legend=dict(orientation="h", y=1.14, x=1, xanchor="right"),
    dragmode="pan",
)
st.plotly_chart(fig, use_container_width=True, config={"scrollZoom": True, "responsive": True})

# --- 四欄真實歷史摘要卡（取代假曲線） ---
st.caption("其餘三欄不畫假線，直接用真實歷史區間對照（起訖／▲高點／▼低點）：")
cols = st.columns(4)
hist_chunks = np.array_split(close_full, 4)
for idx_c, col_box in enumerate(cols):
    st_id = idx_c + 1
    title, sub, _, _, _ = STAGE_META[st_id]
    if st_id == stage:
        col_box.info(
            f"**{title}（現況）**\n\n"
            f"期間：{dates_idx[0].strftime('%y/%m/%d')}～{now_d}\n\n"
            f"▲ {peak_p:.0f}（{peak_d}）\n\n"
            f"▼ {trough_p:.0f}（{trough_d}）"
        )
    else:
        seg = hist_chunks[idx_c]
        hi_i, lo_i = int(np.argmax(seg.values)), int(np.argmin(seg.values))
        col_box.markdown(
            f"**{title}** · {sub}\n\n"
            f"- 期間：{seg.index[0].strftime('%y/%m')}～{seg.index[-1].strftime('%y/%m')}\n"
            f"- ▲ {seg.values[hi_i]:.0f}（{seg.index[hi_i].strftime('%y/%m/%d')}）\n"
            f"- ▼ {seg.values[lo_i]:.0f}（{seg.index[lo_i].strftime('%y/%m/%d')}）"
        )

m1, m2, m3 = st.columns(3)
m1.metric("最新收盤", f"→ {now_p:.0f} 元", now_d)
m2.metric("區間回檔", f"▼ {drawdown * 100:.0f}%", f"高 {peak_d} → {peak_p:.0f}")
m3.metric("情境對照", f"B ▲ {b_px:.0f}", f"C ▼ {c_px:.0f}")
