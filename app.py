import logging, warnings
import numpy as np, pandas as pd, plotly.graph_objects as go, requests, streamlit as st, yfinance as yf

logging.getLogger("yfinance").setLevel(logging.CRITICAL)
warnings.filterwarnings("ignore")
st.set_page_config(page_title="四階段定位", layout="wide")

CN = {"2049": "上銀", "2330": "台積電", "2368": "金像電", "2454": "聯發科", "3008": "大立光", "4919": "新唐", "6227": "茂綸", "6446": "藥華藥", "7765": "中華資安"}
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
MA_COLORS = {13: "#ef4444", 34: "#f472b6", 55: "#3b82f6", 65: "#eab308", 144: "#22c55e", 233: "#fb923c", 260: "#c2410c", 377: "#a16207"}
TOKEN = st.secrets.get("FINMIND_TOKEN", "") if hasattr(st, "secrets") else ""

def to_naive(idx) -> pd.DatetimeIndex:
    dt = pd.to_datetime(idx, errors="coerce")
    if isinstance(dt, pd.Series):
        if dt.dt.tz is not None: dt = dt.dt.tz_convert("Asia/Taipei").dt.tz_localize(None)
        return pd.DatetimeIndex(dt.dt.normalize())
    if getattr(dt, "tz", None) is not None: dt = dt.tz_convert("Asia/Taipei").tz_localize(None)
    return pd.DatetimeIndex(dt).normalize()

@st.cache_data(ttl=600, show_spinner=False)
def fm_get(code: str, dataset: str, start: str) -> pd.DataFrame:
    try:
        p = {"dataset": dataset, "data_id": code, "start_date": start}
        if TOKEN: p["token"] = TOKEN
        return pd.DataFrame(requests.get("https://api.finmindtrade.com/api/v4/data", params=p, timeout=12).json().get("data", []))
    except Exception:
        return pd.DataFrame()

@st.cache_data(ttl=600, show_spinner=False)
def load_price(code: str, fetch_dt: str):
    for sfx in [".TW", ".TWO"]:
        try:
            h = yf.Ticker(code + sfx).history(start=fetch_dt, auto_adjust=True)["Close"].dropna()
            h.index = to_naive(h.index)
            h = h[~h.index.duplicated(keep="last")].sort_index()
            if len(h) >= 2: return h, sfx
        except Exception: pass
    px = fm_get(code, "TaiwanStockPrice", fetch_dt)
    if not px.empty and {"date", "close"} <= set(px.columns):
        px = px.sort_values("date")
        s = pd.Series(pd.to_numeric(px["close"], errors="coerce").values, index=to_naive(px["date"])).dropna()
        s = s[~s.index.duplicated(keep="last")].sort_index()
        if len(s) >= 2: return s, "FinMind"
    return pd.Series(np.linspace(80, 120, 120), index=pd.date_range(fetch_dt, periods=120, freq="B")), "備援"

def near_ma(val: float, row: dict) -> str:
    p = min(MA_PERIODS, key=lambda k: abs(val - row[k]) / max(val, 1.0))
    return f"{p}MA{'上' if val >= row[p] else '下'}"

def norm_y(arr, lo, hi, a=18.0, b=84.0):
    arr = np.asarray(arr, dtype=float)
    return a + (b - a) * np.clip((arr - lo) / (hi - lo if hi != lo else 1.0), -0.05, 1.05)

st.session_state.setdefault("zoom_stage", 0)
c1, c2, c3, c4 = st.columns([1.8, 1.5, 1.4, 1.0])
raw_code = c1.text_input("代號", value="3008", label_visibility="collapsed")
custom_start = c2.text_input("起始日", value="", placeholder="現況起始日", label_visibility="collapsed")
stage_override = c3.selectbox("階段", [0, 1, 2, 3, 4], format_func=lambda x: "預設階段" if x == 0 else STAGE_META[x][0], label_visibility="collapsed")
c4.button("更新", use_container_width=True)
show_ma = st.checkbox("顯示全部 8 條均線", value=True)

code = raw_code.strip().upper().replace(".TW", "").replace(".TWO", "") or "3008"
stock_name = CN.get(code, code)
scene = SCENES.get(code)
start_ts = pd.to_datetime(custom_start.strip() or (scene[3] if scene else "2026-01-01"), errors="coerce")
if pd.isna(start_ts): start_ts = pd.Timestamp("2026-01-01")
fetch_dt = (start_ts - pd.DateOffset(months=60)).strftime("%Y-%m-%d")

close_full, src = load_price(code, fetch_dt)
ma_full = {p: close_full.rolling(p, min_periods=1).mean() for p in MA_PERIODS}
cur_start = start_ts.normalize()
close_cur = close_full[close_full.index >= cur_start]
close_hist = close_full[close_full.index < cur_start]
if len(close_cur) < 2: close_cur = close_full.tail(120)
if len(close_hist) < 12: close_hist = close_full.iloc[: max(1, len(close_full) - len(close_cur))]

cur_vals, cur_dates = close_cur.values.astype(float), close_cur.index
now_p, now_d = float(cur_vals[-1]), cur_dates[-1].strftime("%y/%m/%d")
stage = int(stage_override) if stage_override in (1, 2, 3, 4) else (int(scene[4]) if scene else 1)

eps_s = pd.Series(dtype=float)
fin = fm_get(code, "TaiwanStockFinancialStatements", fetch_dt)
if not fin.empty and {"date", "type", "value"} <= set(fin.columns):
    fc = fin.assign(dt=pd.to_datetime(fin["date"], errors="coerce"), val=pd.to_numeric(fin["value"], errors="coerce")).dropna(subset=["dt", "val"])
    tbl = fc.sort_values("dt").pivot_table(index="dt", columns="type", values="val", aggfunc="last")
    if "EPS" in tbl.columns:
        eps_s = tbl["EPS"].rolling(4).sum().dropna()
        eps_s.index = to_naive(eps_s.index)

pe_s = pd.Series(dtype=float)
per = fm_get(code, "TaiwanStockPER", start_ts.strftime("%Y-%m-%d"))
if not per.empty and {"date", "PER"} <= set(per.columns):
    pc = per.assign(dt=pd.to_datetime(per["date"], errors="coerce"), pe=pd.to_numeric(per["PER"], errors="coerce")).dropna(subset=["dt", "pe"])
    pc = pc[pc["pe"] > 0].sort_values("dt")
    if not pc.empty:
        pe_s = pc.groupby(pc["dt"].dt.to_period("M").dt.to_timestamp())["pe"].last()
        pe_s.index = to_naive(pe_s.index)

other_stages = [s for s in (1, 2, 3, 4) if s != stage]
hist_splits = np.array_split(close_hist, 3) if len(close_hist) >= 3 else [close_hist] * 3
stage_data = {stage: close_cur, **{s: seg for s, seg in zip(other_stages, hist_splits)}}

zoom_stage = int(st.session_state.zoom_stage)
eps_txt = f"{float(eps_s.iloc[-1]):.1f}" if len(eps_s) else "無"
pe_txt = f"{float(pe_s.iloc[-1]):.1f}倍" if len(pe_s) else "無"
st.markdown(f"### {code} {stock_name} `[{src}]` · 目前在 **{STAGE_META[stage][0]}**（{now_d} → **{now_p:.0f}**）｜EPS **{eps_txt}**｜本益比 **{pe_txt}**")

z_cols = st.columns(5)
if z_cols[0].button("全部總覽", use_container_width=True, type="primary" if zoom_stage == 0 else "secondary"):
    st.session_state.zoom_stage = 0; st.rerun()
for s in range(1, 5):
    if z_cols[s].button(f"放大 {STAGE_META[s][0]}", use_container_width=True, type="primary" if zoom_stage == s else "secondary"):
        st.session_state.zoom_stage = s; st.rerun()

hdr_cols, rows = st.columns(4), []
for s in range(1, 5):
    title, desc, accent, _, _ = STAGE_META[s]
    seg = stage_data[s]; sv, sd = seg.values.astype(float), seg.index
    hi_i, lo_i = int(np.argmax(sv)), int(np.argmin(sv))
    hi_v, lo_v = float(sv[hi_i]), float(sv[lo_i])
    hi_row = {p: float(ma_full[p].reindex(sd).ffill().iloc[hi_i]) for p in MA_PERIODS}
    lo_row = {p: float(ma_full[p].reindex(sd).ffill().iloc[lo_i]) for p in MA_PERIODS}
    end_row = {p: float(ma_full[p].reindex(sd).ffill().iloc[-1]) for p in MA_PERIODS}
    above = sum(1 for p in MA_PERIODS if sv[-1] >= end_row[p])
    is_cur = s == stage
    badge = f"<span style='background:{accent};color:#090f1d;padding:1px 6px;border-radius:999px;font-size:10px;font-weight:800;'>目前所在</span>" if is_cur else "<span style='color:#64748b;font-size:10px;'>過去</span>"
    hdr_cols[s - 1].markdown(
        f"<div style='border-top:4px solid {accent};border:2px solid {accent if is_cur or s==zoom_stage else '#1e293b'};padding:6px 8px;background:{'#172554' if is_cur else '#0f172a'};border-radius:6px;'>"
        f"<div style='color:{accent};font-weight:700;font-size:13px;'>{title} {badge}</div>"
        f"<div style='color:#cbd5e1;font-size:10px;'>{desc} · 站上 {above}/8 MA</div>"
        f"<div style='color:#f8fafc;font-size:10.5px;'>▲ {hi_v:.0f} ({near_ma(hi_v, hi_row)}) · ▼ {lo_v:.0f} ({near_ma(lo_v, lo_row)})</div></div>",
        unsafe_allow_html=True,
    )
    rows.append({"階段": ("★ " if is_cur else "") + title, "期間": f"{sd[0].strftime('%y/%m')}～{sd[-1].strftime('%y/%m')}", "高點": f"▲ {hi_v:.0f} ({near_ma(hi_v, hi_row)})", "低點": f"▼ {lo_v:.0f} ({near_ma(lo_v, lo_row)})", "均線": f"{above}/8"})

fig = go.Figure()
if zoom_stage in (1, 2, 3, 4):
    title, desc, accent, _, fill = STAGE_META[zoom_stage]
    seg = stage_data[zoom_stage]; sv, sd = seg.values.astype(float), seg.index
    fig.add_trace(go.Scatter(x=sd, y=sv, mode="lines", name="股價", line=dict(color="#facc15", width=3)))
    if show_ma:
        for p in MA_PERIODS:
            fig.add_trace(go.Scatter(x=sd, y=ma_full[p].reindex(sd).ffill().values, mode="lines", name=f"{p}MA", line=dict(color=MA_COLORS[p], width=1.3)))
    hi_i, lo_i = int(np.argmax(sv)), int(np.argmin(sv))
    fig.add_trace(go.Scatter(x=[sd[hi_i], sd[lo_i]], y=[sv[hi_i], sv[lo_i]], mode="markers+text", name="高低點", marker=dict(size=9, color=["#fb7185", "#34d399"]), text=[f"▲ {sv[hi_i]:.0f}", f"▼ {sv[lo_i]:.0f}"], textposition=["top center", "bottom center"]))
    fig.update_layout(title=f"{title} — {desc}", paper_bgcolor="#090f1d", plot_bgcolor=fill, font=dict(color="#e2e8f0"), height=460, margin=dict(l=45, r=30, t=50, b=50), legend=dict(orientation="h", y=-0.16, x=0.5, xanchor="center"))
else:
    g_lo, g_hi = float(close_full.min()), float(close_full.max())
    for s in range(1, 5):
        title, _, accent, fill, fill_act = STAGE_META[s]
        x0, x1 = s - 1, s; is_cur = s == stage
        fig.add_vrect(x0=x0, x1=x1, fillcolor=fill_act if is_cur else fill, layer="below", line_width=0)
        seg = stage_data[s]; sv, sd = seg.values.astype(float), seg.index
        x_seg = np.linspace(x0 + 0.05, x1 - (0.30 if is_cur else 0.05), len(sv))
        y_seg = norm_y(sv, g_lo, g_hi)
        fig.add_trace(go.Scatter(x=x_seg, y=y_seg, mode="lines", name="股價" if s == 1 else None, showlegend=(s == 1), line=dict(color="#facc15" if is_cur else "#eab308", width=2.6 if is_cur else 1.8)))
        if show_ma:
            for p in MA_PERIODS:
                fig.add_trace(go.Scatter(x=x_seg, y=norm_y(ma_full[p].reindex(sd).ffill().values, g_lo, g_hi), mode="lines", name=f"{p}MA" if s == 1 else None, showlegend=(s == 1), line=dict(color=MA_COLORS[p], width=1.0), opacity=0.65, hoverinfo="skip"))
        if len(eps_s) >= 2:
            fig.add_trace(go.Scatter(x=x_seg, y=norm_y(eps_s.reindex(sd, method="ffill").bfill().values, float(eps_s.min()), float(eps_s.max()), 5, 22), mode="lines", name="EPS" if s == 1 else None, showlegend=(s == 1), line=dict(color="#60a5fa", width=1.5, dash="dash"), hoverinfo="skip"))
        if len(pe_s) >= 2:
            fig.add_trace(go.Scatter(x=x_seg, y=norm_y(pe_s.reindex(sd, method="ffill").bfill().values, float(pe_s.min()), float(pe_s.max()), 7, 26), mode="lines", name="本益比" if s == 1 else None, showlegend=(s == 1), line=dict(color="#e879f9", width=1.5, dash="dot"), hoverinfo="skip"))
        hi_i, lo_i = int(np.argmax(sv)), int(np.argmin(sv))
        fig.add_trace(go.Scatter(x=[x_seg[hi_i], x_seg[lo_i]], y=[y_seg[hi_i], y_seg[lo_i]], mode="markers+text", showlegend=False, marker=dict(size=7, color=["#fb7185", "#34d399"]), text=[f"▲ {sv[hi_i]:.0f}", f"▼ {sv[lo_i]:.0f}"], textposition=["top center", "bottom center"], textfont=dict(color="#f8fafc", size=9.5)))
        if is_cur:
            b_px, a_px, c_px = scene[:3] if scene else (now_p * 1.15, now_p, now_p * 0.75)
            x0_f, y0_f = float(x_seg[-1]), float(y_seg[-1])
            for px, col, dash, lbl in [(b_px, "#fb7185", "solid", f"B ▲ {b_px:.0f}"), (a_px, "#e2e8f0", "dash", f"A ─ {a_px:.0f}"), (c_px, "#34d399", "solid", f"C ▼ {c_px:.0f}")]:
                fig.add_trace(go.Scatter(x=[x0_f, x1 - 0.02], y=[y0_f, float(norm_y([px], g_lo, g_hi)[0])], mode="lines+text", showlegend=False, line=dict(color=col, width=2, dash=dash), text=["", lbl], textposition="middle right", textfont=dict(color=col, size=9.5)))
    cur_t, _, cur_a, _, _ = STAGE_META[stage]
    fig.add_shape(type="rect", x0=stage - 1, x1=stage, y0=0, y1=100, line=dict(color=cur_a, width=2.2), layer="above")
    fig.add_annotation(x=stage - 0.5, y=97.5, text=f"▼ 目前：{cur_t}", showarrow=False, font=dict(color="#090f1d", size=11), bgcolor=cur_a, borderpad=3)
    fig.update_layout(paper_bgcolor="#090f1d", plot_bgcolor="#090f1d", font=dict(color="#e2e8f0"), height=460, margin=dict(l=10, r=10, t=20, b=60), xaxis=dict(range=[0, 4], showgrid=False, tickvals=[0.5, 1.5, 2.5, 3.5], ticktext=[STAGE_META[k][0] for k in range(1, 5)]), yaxis=dict(range=[0, 100], showticklabels=False, showgrid=False), legend=dict(orientation="h", y=-0.16, x=0.5, xanchor="center"))

st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False, "responsive": True})

b_px, a_px, c_px = scene[:3] if scene else (now_p * 1.15, now_p, now_p * 0.75)
d1, d2, d3 = st.columns(3)
d1.info(f"**位置：{scene[5] if scene else STAGE_META[stage][0]}**")
d2.warning(f"**還缺：{scene[6] if scene else '追蹤營收毛利'}**")
d3.success(f"**看點：{scene[7] if scene else f'B ▲ {b_px:.0f} / C ▼ {c_px:.0f}'}**")
st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
