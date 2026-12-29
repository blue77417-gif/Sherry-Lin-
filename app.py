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

st.set_page_config(page_title="股票四階段｜起承轉合", layout="wide")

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

# (B情境價, A基準價, C情境價, 預設起始日)
SCENES = {
    "2368": (725.0, 587.0, 325.0, "2023-03-01"),
    "3008": (5200.0, 3845.0, 2430.0, "2025-01-01"),
    "4919": (131.0, 117.5, 87.0, "2024-06-01"),
    "6227": (135.0, 96.0, 74.0, "2023-12-01"),
    "7765": (775.0, 675.0, 304.0, "2025-09-01"),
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
    377: "#92400e",
}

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
        resp = requests.get(
            "https://api.finmindtrade.com/api/v4/data", params=params, timeout=12
        )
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
            close_full = pd.Series(
                px["close"].astype(float).values, index=to_naive(px["date"])
            ).dropna()
            close_full = close_full[~close_full.index.duplicated(keep="last")].sort_index()
            src = "FinMind"

    if close_full.empty:
        close_full = pd.Series(
            np.linspace(80, 120, 120), index=pd.date_range(start_dt, periods=120, freq="B")
        )
        src = "備援線"

    return close_full, src


with st.form("dashboard_form"):
    c1, c2, c3, c4 = st.columns([2, 1.5, 1.4, 1])
    raw_code = c1.text_input("股票代號（例：2368、3008、6227、7765）", value="2368")
    custom_start = c2.text_input("起始日（留空則用預設／情境日）", value="")
    stage_override = c3.selectbox(
        "目前所在區塊",
        options=[0, 1, 2, 3, 4],
        format_func=lambda x: "自動判定" if x == 0 else f"第 {x} 欄",
        index=0,
    )
    submitted = c4.form_submit_button("開始分析")

t1, t2 = st.columns([1.6, 3.4])
show_ma_overlay = t1.checkbox("疊加均線（預設只看 股價 / EPS / 本益比）", value=False)
show_all_ma = (
    st.checkbox("展開全部 8 條 MA（取消則只看 65 / 260）", value=False)
    if show_ma_overlay
    else False
)
plot_ma_periods = (MA_PERIODS if show_all_ma else [65, 260]) if show_ma_overlay else []
t2.caption("支援手機雙指縮放；歷史走勢拆入四個區塊，箭頭一律在數字前。")

code = raw_code.strip().upper().replace(".TW", "").replace(".TWO", "") or "2368"
scene = SCENES.get(code)
start_dt = custom_start.strip() or (scene[3] if scene else "2024-01-01")
fetch_dt = (pd.to_datetime(start_dt) - pd.DateOffset(months=24)).strftime("%Y-%m-%d")

with st.spinner(f"正在載入 {code} 價量與財報..."):
    close_full, src = load_price(code, start_dt, fetch_dt)
    ma_full = {p: close_full.rolling(p, min_periods=1).mean() for p in MA_PERIODS}
    close = close_full[close_full.index >= pd.to_datetime(start_dt).normalize()]
    if len(close) < 2:
        close = close_full
    ma_series = {p: ma_full[p].reindex(close.index).ffill() for p in MA_PERIODS}

    name = CN.get(code, code)
    now_p = float(close.iloc[-1])
    ma_now = {p: float(ma_series[p].iloc[-1]) for p in MA_PERIODS}

    yoy_txt = margin_txt = eps_txt = pe_txt = "無資料"
    yoy_v = eps_v = eps_g = None
    eps_s = pd.Series(dtype=float)

    rev = fm_get(code, "TaiwanStockMonthRevenue", start_dt)
    if not rev.empty and {"revenue_year", "revenue_month", "revenue"} <= set(rev.columns):
        tbl = rev.sort_values(["revenue_year", "revenue_month"]).set_index(
            ["revenue_year", "revenue_month"]
        )["revenue"]
        yr, mo = tbl.index[-1]
        prev = tbl.get((yr - 1, mo))
        if prev and prev > 0:
            yoy_v = tbl[(yr, mo)] / prev - 1
            yoy_txt = f"{mo}月 年增 {yoy_v * 100:+.0f}%"

    fin = fm_get(code, "TaiwanStockFinancialStatements", start_dt)
    if not fin.empty and {"date", "type", "value"} <= set(fin.columns):
        tbl = fin.sort_values("date").pivot_table(
            index="date", columns="type", values="value", aggfunc="last"
        )
        if {"GrossProfit", "Revenue"} <= set(tbl.columns):
            gm = (tbl["GrossProfit"] / tbl["Revenue"].replace(0, np.nan) * 100).dropna().tail(3)
            if len(gm) >= 2:
                arrow = "▲" if gm.iloc[-1] >= gm.iloc[-2] else "▼"
                margin_txt = (
                    f"{gm.iloc[-3]:.1f} → {gm.iloc[-2]:.1f} → {gm.iloc[-1]:.1f}%  {arrow}"
                    if len(gm) >= 3
                    else f"{gm.iloc[-2]:.1f} → {gm.iloc[-1]:.1f}%  {arrow}"
                )
        if "EPS" in tbl.columns:
            eps_s = tbl["EPS"].rolling(4).sum().dropna()
            if len(eps_s) >= 1:
                eps_v = float(eps_s.iloc[-1])
                eps_txt = f"{eps_v:.2f} 元" + (" (虧損)" if eps_v < 0 else "")
            if len(eps_s) >= 5 and eps_s.iloc[-5] > 0:
                eps_g = eps_s.iloc[-1] / eps_s.iloc[-5] - 1

    per = fm_get(code, "TaiwanStockPER", start_dt)
    if not per.empty and {"date", "PER"} <= set(per.columns):
        pe_s = per.groupby(per["date"].astype(str).str[:7])["PER"].last().dropna()
        pe_s = pe_s[pe_s > 0]
        if len(pe_s) >= 1:
            pe_txt = f"{pe_s.iloc[-1]:.1f} 倍"

c_vals = close.values.astype(float)
peak_p = float(np.max(c_vals))
trough_p = float(np.min(c_vals))
drawdown_from_peak = (peak_p - now_p) / peak_p if peak_p > 0 else 0.0
gain_from_trough = (now_p - trough_p) / trough_p if trough_p > 0 else 0.0
eps_up = eps_v is not None and eps_v > 0 and eps_g is not None and eps_g >= 0.15

stage = 1
if stage_override in (1, 2, 3, 4):
    stage = int(stage_override)
elif drawdown_from_peak >= 0.35 and (eps_g is None or eps_g < 0.05):
    stage = 4
elif drawdown_from_peak >= 0.18 and gain_from_trough >= 0.25:
    stage = 3
elif eps_up and drawdown_from_peak < 0.18:
    stage = 2

# --- Plotly 四階段起承轉合主圖 ---
fig_p = go.Figure()

stage_defs = [
    (0, 1, "① 初升段（起）", "rgba(45, 212, 191, 0.16)", "#2dd4bf", "起點試探／估值先動"),
    (1, 2, "② 主升段（承）", "rgba(251, 113, 133, 0.16)", "#fb7185", "拉回承接／EPS 跟上"),
    (2, 3, "③ 末升段（轉）", "rgba(96, 165, 250, 0.16)", "#60a5fa", "高檔震盪／估值消化"),
    (3, 4, "④ 空頭（合）", "rgba(167, 139, 250, 0.16)", "#a78bfa", "回檔整理／等待新底"),
]

for x0, x1, st_lbl, fill_c, line_c, sub_txt in stage_defs:
    is_cur = (x0 + 1) == stage
    fig_p.add_vrect(
        x0=x0,
        x1=x1,
        fillcolor=fill_c.replace("0.16", "0.26" if is_cur else "0.08"),
        layer="below",
        line_width=0,
    )
    if x0 > 0:
        fig_p.add_vline(x=x0, line_width=1, line_color="#1e293b")
    fig_p.add_annotation(
        x=x0 + 0.04,
        y=1.04,
        text=f"<b>{st_lbl}</b><br><span style='font-size:11px;color:#cbd5e1'>{sub_txt}</span>",
        showarrow=False,
        xanchor="left",
        yanchor="top",
        font=dict(color=line_c, size=13),
        align="left",
    )

splits = np.array_split(np.arange(len(c_vals)), 4)
lo, hi = np.quantile(c_vals, 0.01), np.quantile(c_vals, 0.99)
span = hi - lo if hi != lo else 1.0

stage_tags = []
for i, idx in enumerate(splits):
    if len(idx) == 0:
        stage_tags.append("無資料")
        continue
    seg_vals = c_vals[idx]
    seg_min, seg_max, seg_end = (
        float(np.min(seg_vals)),
        float(np.max(seg_vals)),
        float(seg_vals[-1]),
    )
    x_seg = np.linspace(i + 0.06, i + 0.94, len(seg_vals))
    y_seg = 0.16 + 0.46 * np.clip((seg_vals - lo) / span, 0.0, 1.0)

    if show_ma_overlay:
        for p in plot_ma_periods:
            m_seg = ma_series[p].values.astype(float)[idx]
            y_m = 0.16 + 0.46 * np.clip((m_seg - lo) / span, 0.0, 1.0)
            fig_p.add_trace(
                go.Scatter(
                    x=x_seg,
                    y=y_m,
                    mode="lines",
                    name=f"{p}MA",
                    line=dict(color=MA_COLORS[p], width=1.1),
                    opacity=0.65,
                    showlegend=(i == 0),
                    customdata=m_seg,
                    hovertemplate=f"{p}MA: %{{customdata:.1f}}<extra></extra>",
                )
            )

    fig_p.add_trace(
        go.Scatter(
            x=x_seg,
            y=y_seg,
            mode="lines",
            name="股價",
            showlegend=(i == 0),
            line=dict(color="#facc15", width=2.4),
            customdata=seg_vals,
            hovertemplate="股價: %{customdata:.1f}<extra></extra>",
        )
    )

    if i == 0:
        tag = f"初升 → {seg_min:.0f} ～ {seg_max:.0f}"
    elif i == 1:
        tag = f"主升 → {seg_min:.0f} ～ {seg_max:.0f}"
    elif i == 2:
        tag = f"末升 高 {seg_max:.0f} / 終 {seg_end:.0f}"
    else:
        tag = f"空頭/整理 → {seg_min:.0f} ～ {seg_max:.0f}"
    stage_tags.append(tag)

    fig_p.add_annotation(
        x=i + 0.50,
        y=0.73,
        text=tag,
        showarrow=False,
        font=dict(color="#f8fafc", size=11),
        bgcolor="#0f172a",
        bordercolor="#334155",
        borderwidth=1,
        borderpad=4,
    )

x_eps = np.linspace(0.08, 3.92, 120)
if len(eps_s) >= 2:
    rec = eps_s.tail(6).values
    ei = np.interp(np.linspace(0, 1, len(x_eps)), np.linspace(0, 1, len(rec)), rec)
    en = (
        np.full_like(ei, 0.5)
        if ei.max() == ei.min()
        else (ei - ei.min()) / (ei.max() - ei.min())
    )
    y_eps = np.clip(0.14 + 0.32 * en, 0.10, 0.52)
else:
    y_eps = 0.14 + 0.24 * np.sin(np.linspace(0, np.pi, len(x_eps)))

y_pe = 0.13 + 0.28 * np.exp(-((x_eps - 1.8) ** 2) / 2.2)
fig_p.add_trace(
    go.Scatter(
        x=x_eps,
        y=y_eps,
        mode="lines",
        name="EPS",
        line=dict(color="#60a5fa", width=2, dash="dash"),
        opacity=0.85,
    )
)
fig_p.add_trace(
    go.Scatter(
        x=x_eps,
        y=y_pe,
        mode="lines",
        name="本益比",
        line=dict(color="#e879f9", width=2, dash="dot"),
        opacity=0.85,
    )
)

cur_x = (stage - 1) + 0.80
y_now = float(0.16 + 0.46 * np.clip((now_p - lo) / span, 0.0, 1.0))
fig_p.add_vline(x=cur_x, line_width=1.5, line_dash="dot", line_color="#cbd5e1")
fig_p.add_trace(
    go.Scatter(
        x=[cur_x],
        y=[y_now],
        mode="markers",
        name="現在位置",
        marker=dict(size=12, color="#facc15", line=dict(color="white", width=2)),
    )
)
fig_p.add_annotation(
    x=cur_x,
    y=0.83,
    text=f"現在 → {now_p:.0f}",
    showarrow=False,
    font=dict(color="#090f1d", size=11),
    bgcolor="white",
    borderpad=4,
)

b_px, a_px, c_px = scene[:3] if scene else (now_p * 1.15, now_p, max(trough_p, now_p * 0.75))
b_pct, c_pct = (b_px / now_p - 1) * 100, (c_px / now_p - 1) * 100
x_fut = np.linspace(cur_x, min(3.92, cur_x + 0.48), 25)
yb = float(np.clip(y_now + b_pct / 100 * 0.35, 0.45, 0.78))
ya = float(np.clip(y_now, 0.25, 0.66))
yc = float(np.clip(y_now + c_pct / 100 * 0.35, 0.12, 0.44))

for y_t, col, dash_s, lbl, bg_c in [
    (yb, "#fb7185", "solid", f"B  ▲ {b_px:.0f} ({b_pct:+.0f}%)", "#881337"),
    (ya, "#e2e8f0", "dash", f"A  ─ {a_px:.0f} (持平)", "#1e293b"),
    (yc, "#34d399", "solid", f"C  ▼ {c_px:.0f} ({c_pct:+.0f}%)", "#064e3b"),
]:
    fig_p.add_trace(
        go.Scatter(
            x=x_fut,
            y=np.linspace(y_now, y_t, len(x_fut)),
            mode="lines",
            showlegend=False,
            line=dict(color=col, width=2.5, dash=dash_s),
        )
    )
    fig_p.add_annotation(
        x=min(3.97, x_fut[-1] + 0.02),
        y=y_t,
        text=lbl,
        showarrow=False,
        xanchor="right",
        font=dict(color="white", size=10.5),
        bgcolor=bg_c,
        bordercolor=col,
        borderwidth=1,
        borderpad=3,
    )

fig_p.update_layout(
    title=f"{code} {name}（線＋財＋數據）[{src}]",
    paper_bgcolor="#090f1d",
    plot_bgcolor="#090f1d",
    font=dict(color="#e2e8f0"),
    height=540,
    margin=dict(l=20, r=20, t=80, b=35),
    xaxis=dict(
        range=[0, 4],
        showgrid=False,
        tickvals=[0.5, 1.5, 2.5, 3.5],
        ticktext=["① 初升段", "② 主升段", "③ 末升段", "④ 空頭"],
    ),
    yaxis=dict(range=[-0.02, 1.12], showticklabels=False, showgrid=False),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    dragmode="pan",
)

st.plotly_chart(
    fig_p,
    use_container_width=True,
    config={"scrollZoom": True, "displayModeBar": True, "responsive": True},
)

above = sum(1 for p in MA_PERIODS if now_p >= ma_now[p])
m1, m2, m3, m4 = st.columns(4)
m1.metric(f"{name} {code}", f"{now_p:.0f} 元", close.index[-1].strftime("%m/%d"))
m2.metric("本益比", pe_txt, yoy_txt)
m3.metric("近四季 EPS", eps_txt, f"毛利率 {margin_txt}")
m4.metric(f"目前第 {stage} 欄", f"回檔 {drawdown_from_peak * 100:.0f}%", f"高 {peak_p:.0f} / 站上 {above}/8")

d1, d2, d3 = st.columns(3)
d1.info(f"**位置：第 {stage} 欄（本益比 {pe_txt}）**\n\n{stage_tags[0]}｜{stage_tags[1]}")
d2.warning(f"**還缺：起承轉合驗證**\n\n{stage_tags[2]}｜{stage_tags[3]}")
d3.success(f"**看點：EPS {eps_txt}**\n\n現在 {now_p:.0f} 對照 B ▲ {b_px:.0f} / C ▼ {c_px:.0f}")
