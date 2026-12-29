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
            close_full = pd.Series(px["close"].astype(float).values, index=to_naive(px["date"])).dropna()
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
    st.session_state.zoom_stage = 0  # 0 = 全部四階段縮圖, 1..4 = 單獨放大該階段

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
fetch_dt = (pd.to_datetime(start_dt) - pd.DateOffset(months=60)).strftime("%Y-%m-%d")

close_full, src = load_price(code, fetch_dt)
ma_full = {p: close_full.rolling(p, min_periods=1).mean() for p in MA_PERIODS}

cur_start = pd.to_datetime(start_dt).normalize()
close_cur = close_full[close_full.index >= cur_start]
close_hist = close_full[close_full.index < cur_start]
if len(close_cur) < 2:
    close_cur = close_full.tail(120)
if len(close_hist) < 12:
    close_hist = close_full.iloc[: max(1, len(close_full) - len(close_cur))]

name = CN.get(code, code)
cur_vals = close_cur.values.astype(float)
cur_dates = close_cur.index
now_p = float(cur_vals[-1])
now_d = cur_dates[-1].strftime("%y/%m/%d")
stage = int(stage_override) if stage_override in (1, 2, 3, 4) else (int(scene[4]) if scene else 1)

eps_s = pd.Series(dtype=float)
fin = fm_get(code, "TaiwanStockFinancialStatements", fetch_dt)
if not fin.empty and {"date", "type", "value"} <= set(fin.columns):
    tbl = fin.sort_values("date").pivot_table(index="date", columns="type", values="value", aggfunc="last")
    if "EPS" in tbl.columns:
        eps_s = tbl["EPS"].rolling(4).sum().dropna()
        eps_s.index = to_naive(eps_s.index)

pe_s = pd.Series(dtype=float)
per = fm_get(code, "TaiwanStockPER", start_dt)
if not per.empty and {"date", "PER"} <= set(per.columns):
    pe_s = per.groupby(to_naive(per["date"]))["PER"].last().dropna()
    pe_s = pe_s[pe_s > 0]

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
    f"### {code} {name} `[{src}]` · 目前在 **{STAGE_META[stage][0]}**（{now_d} → **{now_p:.0f} 元**）"
    f"｜檢視：**{zoom_label}**｜EPS **{eps_now_txt}**｜本益比 **{pe_now_txt}**"
)

# 點擊放大切換列
z_cols = st.columns(5)
if z_cols[0].button("全部總覽", use_container_width=True, type="primary" if zoom_stage == 0 else "secondary"):
    st.session_state.zoom_stage = 0
    st.rerun()
for st_id in range(1, 5):
    btn_txt = f"放大 {STAGE_META[st_id][0]}"
    if z_cols[st_id].button(btn_txt, use_container_width=True, type="primary" if zoom_stage == st_id else "secondary"):
        st.session_state.zoom_stage = st_id
        st.rerun()

# 四欄卡片（同時標示目前所在階段與高低點均線配合）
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
    # 單一階段放大檢視（真實日期與真實價位軸，不壓縮）
    z_title, z_desc, z_accent, _, z_fill = STAGE_META[zoom_stage]
    seg = stage_data[zoom_stage]
    s_vals = seg.values.astype(float)
    s_dates = seg.index
    is_cur = zoom_stage == stage

    fig.add_trace(go.Scatter(
        x=s_dates, y=s_vals, mode="lines", name="股價",
        line=dict(color="#facc15", width=3.0),
        hovertemplate="%{x|%y/%m/%d} · 股價 → %{y:.1f}<extra></extra>",
    ))
    if show_ma_all:
        for p in MA_PERIODS:
            ma_v = ma_full[p].reindex(s_dates).ffill().values
            fig.add_trace(go.Scatter(
                x=s_dates, y=ma_v, mode="lines", name=f"{p}MA",
                line=dict(color=MA_COLORS[p], width=1.4), opacity=0.85,
                hovertemplate=f"%{{x|%y/%m/%d}} · {p}MA → %{{y:.1f}}<extra></extra>",
            ))

    hi_i, lo_i = int(np.argmax(s_vals)), int(np.argmin(s_vals))
    hi_v, lo_v = float(s_vals[hi_i]), float(s_vals[lo_i])
    hi_ma_row = {p: float(ma_full[p].reindex(s_dates).ffill().iloc[hi_i]) for p in MA_PERIODS}
    lo_ma_row = {p: float(ma_full[p].reindex(s_dates).ffill().iloc[lo_i]) for p in MA_PERIODS}

    pts_x = [s_dates[hi_i], s_dates[lo_i]]
    pts_y = [hi_v, lo_v]
    pts_txt = [
        f"▲ {hi_v:.0f} ({s_dates[hi_i].strftime('%y/%m/%d')}·{nearest_ma_label(hi_v, hi_ma_row)})",
        f"▼ {lo_v:.0f} ({s_dates[lo_i].strftime('%y/%m/%d')}·{nearest_ma_label(lo_v, lo_ma_row)})",
    ]
    pts_col = ["#fb7185", "#34d399"]
    pts_pos = ["top center", "bottom center"]

    if is_cur:
        pts_x.append(s_dates[-1])
        pts_y.append(float(s_vals[-1]))
        pts_txt.append(f"→ {float(s_vals[-1]):.0f} (現況)")
        pts_col.append("#ffffff")
        pts_pos.append("top left")

        b_px, a_px, c_px = scene[:3] if scene else (now_p * 1.15, now_p, max(lo_v, now_p * 0.75))
        x_end = s_dates[-1] + pd.Timedelta(days=25)
        for target_px, col, dash, lbl in [
            (b_px, "#fb7185", "solid", f"B ▲ {b_px:.0f}"),
            (a_px, "#e2e8f0", "dash", f"A ─ {a_px:.0f}"),
            (c_px, "#34d399", "solid", f"C ▼ {c_px:.0f}"),
        ]:
            fig.add_trace(go.Scatter(
                x=[s_dates[-1], x_end], y=[float(s_vals[-1]), target_px],
                mode="lines+text", showlegend=False,
                line=dict(color=col, width=2.2, dash=dash),
                text=["", lbl], textposition="middle right",
                textfont=dict(color=col, size=11),
            ))

    fig.add_trace(go.Scatter(
        x=pts_x, y=pts_y, mode="markers+text", name="關鍵點",
        marker=dict(size=10, color=pts_col, line=dict(color="#090f1d", width=1.5)),
        text=pts_txt, textposition=pts_pos, textfont=dict(color="#f8fafc", size=11),
    ))

    fig.update_layout(
        title=f"{z_title}{' · 目前所在' if is_cur else ' · 過去區間'} — {z_desc}",
        paper_bgcolor="#090f1d", plot_bgcolor=z_fill, font=dict(color="#e2e8f0"),
        height=490, margin=dict(l=45, r=85, t=55, b=55),
        legend=dict(orientation="h", y=-0.16, x=0.5, xanchor="center"),
        hovermode="x unified",
    )
else:
    # 全部四階段縮圖總覽
    g_lo, g_hi = float(np.min(close_full.values)), float(np.max(close_full.values))

    for st_id in range(1, 5):
        title, _, accent, fill, fill_act = STAGE_META[st_id]
        x0, x1 = st_id - 1, st_id
        is_cur = st_id == stage
        fig.add_vrect(x0=x0, x1=x1, fillcolor=fill_act if is_cur else fill, layer="below", line_width=0)
        if x0 > 0:
            fig.add_vline(x=x0, line_width=1, line_color="#334155")

        seg = stage_data[st_id]
        s_vals = seg.values.astype(float)
        s_dates = seg.index
        x_right = (x1 - 0.30) if is_cur else (x1 - 0.05)
        x_seg = np.linspace(x0 + 0.05, x_right, len(s_vals))
        y_seg = scale_in_band(s_vals, g_lo, g_hi)

        fig.add_trace(go.Scatter(
            x=x_seg, y=y_seg, mode="lines",
            name="股價" if st_id == 1 else None,
            showlegend=(st_id == 1),
            line=dict(color="#facc15" if is_cur else "#eab308", width=2.8 if is_cur else 1.9),
            opacity=1.0 if is_cur else 0.80,
            customdata=np.column_stack([[d.strftime("%y/%m/%d") for d in s_dates], s_vals]),
            hovertemplate=f"{title} %{{customdata[0]}} · 股價 → %{{customdata[1]:.1f}}<extra></extra>",
        ))

        if show_ma_all:
            for p in MA_PERIODS:
                ma_v = ma_full[p].reindex(s_dates).ffill().values
                y_ma = scale_in_band(ma_v, g_lo, g_hi)
                fig.add_trace(go.Scatter(
                    x=x_seg, y=y_ma, mode="lines",
                    name=f"{p}MA" if st_id == 1 else None,
                    showlegend=(st_id == 1),
                    line=dict(color=MA_COLORS[p], width=1.0),
                    opacity=0.72 if is_cur else 0.48,
                    hoverinfo="skip",
                ))

        if len(eps_s) >= 2:
            eps_al = eps_s.reindex(s_dates, method="ffill").bfill().values
            y_eps = scale_in_band(eps_al, float(eps_s.min()), float(eps_s.max()), 5.0, 22.0)
            fig.add_trace(go.Scatter(
                x=x_seg, y=y_eps, mode="lines",
                name="EPS" if st_id == 1 else None,
                showlegend=(st_id == 1),
                line=dict(color="#60a5fa", width=1.5, dash="dash"),
                hoverinfo="skip",
            ))
        if len(pe_s) >= 2:
            pe_al = pe_s.reindex(s_dates, method="ffill").bfill().values
            y_pe = scale_in_band(pe_al, float(pe_s.min()), float(pe_s.max()), 7.0, 26.0)
            fig.add_trace(go.Scatter(
                x=x_seg, y=y_pe, mode="lines",
                name="本益比" if st_id == 1 else None,
                showlegend=(st_id == 1),
                line=dict(color="#e879f9", width=1.5, dash="dot"),
                hoverinfo="skip",
            ))

        hi_i, lo_i = int(np.argmax(s_vals)), int(np.argmin(s_vals))
        hi_v, lo_v = float(s_vals[hi_i]), float(s_vals[lo_i])
        hi_ma_row = {p: float(ma_full[p].reindex(s_dates).ffill().iloc[hi_i]) for p in MA_PERIODS}
        lo_ma_row = {p: float(ma_full[p].reindex(s_dates).ffill().iloc[lo_i]) for p in MA_PERIODS}

        fig.add_trace(go.Scatter(
            x=[x_seg[hi_i], x_seg[lo_i]],
            y=[y_seg[hi_i], y_seg[lo_i]],
            mode="markers+text", showlegend=False,
            marker=dict(size=7.5, color=["#fb7185", "#34d399"]),
            text=[f"▲ {hi_v:.0f} ({nearest_ma_label(hi_v, hi_ma_row)})", f"▼ {lo_v:.0f} ({nearest_ma_label(lo_v, lo_ma_row)})"],
            textposition=["top center", "bottom center"],
            textfont=dict(color="#f8fafc", size=9),
            hoverinfo="skip",
        ))

        if is_cur:
            b_px, a_px, c_px = scene[:3] if scene else (now_p * 1.15, now_p, max(float(np.min(s_vals)), now_p * 0.75))
            b_pct, c_pct = (b_px / now_p - 1) * 100, (c_px / now_p - 1) * 100
            x_now, y_now = float(x_seg[-1]), float(y_seg[-1])
            fig.add_trace(go.Scatter(
                x=[x_now], y=[y_now], mode="markers+text", showlegend=False,
                marker=dict(size=10, color="#ffffff", line=dict(color="#facc15", width=2)),
                text=[f"→ {now_p:.0f}"], textposition="top left",
                textfont=dict(color="#ffffff", size=10),
            ))
            x_end = x1 - 0.03
            for target_px, col, dash, lbl in [
                (b_px, "#fb7185", "solid", f"B ▲ {b_px:.0f} ({b_pct:+.0f}%)"),
                (a_px, "#e2e8f0", "dash", f"A ─ {a_px:.0f}"),
                (c_px, "#34d399", "solid", f"C ▼ {c_px:.0f} ({c_pct:+.0f}%)"),
            ]:
                y_t = float(scale_in_band([target_px], g_lo, g_hi)[0])
                fig.add_trace(go.Scatter(
                    x=[x_now, x_end], y=[y_now, y_t], mode="lines+text", showlegend=False,
                    line=dict(color=col, width=2.0, dash=dash),
                    text=["", lbl], textposition="middle right",
                    textfont=dict(color=col, size=9.5),
                ))

    cur_title, _, cur_accent, _, _ = STAGE_META[stage]
    fig.add_shape(
        type="rect", x0=stage - 1, x1=stage, y0=0, y1=100,
        line=dict(color=cur_accent, width=2.2), fillcolor="rgba(0,0,0,0)", layer="above",
    )
    fig.add_annotation(
        x=stage - 0.5, y=97.5, text=f"▼ 目前：{cur_title}", showarrow=False,
        font=dict(color="#090f1d", size=11), bgcolor=cur_accent, borderpad=3,
    )
    fig.update_layout(
        paper_bgcolor="#090f1d", plot_bgcolor="#090f1d", font=dict(color="#e2e8f0"),
        height=470, margin=dict(l=10, r=10, t=20, b=65),
        xaxis=dict(range=[0, 4], showgrid=False, tickvals=[0.5, 1.5, 2.5, 3.5],
                   ticktext=[STAGE_META[k][0] for k in range(1, 5)]),
        yaxis=dict(range=[0, 100], showticklabels=False, showgrid=False),
        legend=dict(orientation="h", y=-0.16, x=0.5, xanchor="center"),
        hovermode="closest",
    )

st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False, "responsive": True})

b_px, a_px, c_px = scene[:3] if scene else (now_p * 1.15, now_p, max(float(np.min(cur_vals)), now_p * 0.75))
pos_txt = scene[5] if scene else f"{STAGE_META[stage][0]}（本益比 {pe_now_txt}）"
lack_txt = scene[6] if scene else "追蹤營收與毛利率確認"
watch_txt = scene[7] if scene else f"現況 → {now_p:.0f} 對照 B ▲ {b_px:.0f} / C ▼ {c_px:.0f}"

d1, d2, d3 = st.columns(3)
d1.info(f"**位置：{pos_txt}**")
d2.warning(f"**還缺：{lack_txt}**")
d3.success(f"**看點：{watch_txt}**")

st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)
