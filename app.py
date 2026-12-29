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
    1: {
        "title": "① 初升段",
        "lines": ["需求來了，", "供給不足，", "本益比先拉"],
        "accent": "#2dd4bf",
        "fill": "rgba(45, 212, 191, 0.14)",
        "fill_active": "rgba(45, 212, 191, 0.28)",
    },
    2: {
        "title": "② 主升段",
        "lines": ["供給小量增加，", "EPS開始增長，", "本益比維持在高檔往上推"],
        "accent": "#fb7185",
        "fill": "rgba(251, 113, 133, 0.14)",
        "fill_active": "rgba(251, 113, 133, 0.28)",
    },
    3: {
        "title": "③ 末升段",
        "lines": ["供給大量出爐，", "EPS跳升，", "本益比下滑"],
        "accent": "#60a5fa",
        "fill": "rgba(96, 165, 250, 0.14)",
        "fill_active": "rgba(96, 165, 250, 0.28)",
    },
    4: {
        "title": "④ 空頭",
        "lines": ["供需已經平衡，", "獲利持平或下滑，", "本益比繼續下滑"],
        "accent": "#a78bfa",
        "fill": "rgba(167, 139, 250, 0.14)",
        "fill_active": "rgba(167, 139, 250, 0.28)",
    },
}

# (B情境價, A基準價, C情境價, 預設起始日, 預設欄位, 位置, 還缺, 看點)
SCENES = {
    "2368": (
        725.0,
        587.0,
        325.0,
        "2026-05-01",
        3,
        "末升段前段（本益比從 57 掉到 17）",
        "拉貨不放緩的證明",
        "Q4 毛利率能否守住 38%～39.2%",
    ),
    "3008": (
        5200.0,
        3845.0,
        2430.0,
        "2026-01-01",
        1,
        "初升段（估值拉回，題材先動）",
        "CPO 營收進來、本業毛利率止跌",
        "FA 產能開出進度（2027 Q2 底）",
    ),
    "4919": (
        131.0,
        117.5,
        87.0,
        "2026-01-01",
        1,
        "初升段觀察",
        "營收與毛利率同步回升",
        "庫存去化與法人買盤",
    ),
    "6227": (
        135.0,
        96.0,
        74.0,
        "2026-01-01",
        3,
        "末升段（量增為主，本益比 18.6→6.9）",
        "營業現金流轉正",
        "Q4 毛利率能否回到 9% 以上",
    ),
    "7765": (
        775.0,
        675.0,
        304.0,
        "2025-09-01",
        1,
        "初升段（本益比急拉，約 58 倍）",
        "獲利與單季 EPS 正式跟上",
        "Q4 EPS 與在手專案入帳",
    ),
}

# 各欄先前參考區間：(起訖時間, 高點時間, ▲ 高點價, 低點時間, ▼ 低點價, 模擬形狀)
REF_HISTORY = {
    "3008": {
        1: ("26/01～26/12", "26/08", 7995.0, "26/01", 2155.0, "spike_pull"),
        2: ("25/01～25/12", "25/08", 4820.0, "25/03", 2680.0, "climb"),
        3: ("24/01～25/04", "24/07", 3120.0, "24/01", 2290.0, "top_roll"),
        4: ("24/04～25/12", "25/04", 3120.0, "25/12", 2495.0, "slide"),
    },
    "2368": {
        1: ("23/03～23/12", "23/12", 257.0, "23/03", 97.0, "climb"),
        2: ("24/03～25/06", "25/02", 1390.0, "24/03", 257.0, "surge"),
        3: ("25/07～26/12", "26/05", 1580.0, "26/12", 587.0, "top_roll"),
        4: ("23/01～23/06", "23/05", 185.0, "23/03", 97.0, "slide"),
    },
    "6227": {
        1: ("23/12～24/06", "24/06", 82.6, "23/12", 41.0, "climb"),
        2: ("24/06～25/07", "25/05", 99.3, "24/06", 82.6, "surge"),
        3: ("25/07～26/12", "26/06", 151.5, "26/12", 96.0, "top_roll"),
        4: ("22/06～23/11", "22/08", 68.0, "23/10", 38.5, "slide"),
    },
    "7765": {
        1: ("25/09～26/12", "26/12", 675.0, "25/09", 237.0, "surge"),
        2: ("25/09～26/02", "26/01", 308.0, "25/09", 237.0, "climb"),
        3: ("25/09～26/09", "25/09", 302.0, "26/09", 237.0, "top_roll"),
        4: ("25/09～26/09", "25/09", 302.0, "26/09", 237.0, "slide"),
    },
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
            hist = (
                yf.Ticker(code + suffix)
                .history(start=fetch_dt, auto_adjust=True)["Close"]
                .dropna()
            )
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


def make_ref_curve(low_v: float, high_v: float, shape: str, n: int = 36) -> np.ndarray:
    t = np.linspace(0, 1, n)
    if shape == "spike_pull":
        raw = np.where(t < 0.55, t / 0.55, 1.0 - 0.65 * ((t - 0.55) / 0.45))
    elif shape == "climb":
        raw = t**0.85
    elif shape == "surge":
        raw = 0.15 + 0.85 * (t**1.35)
    elif shape == "top_roll":
        raw = 0.85 + 0.15 * np.sin(t * np.pi * 2.2) - 0.25 * t
    else:
        raw = 1.0 - 0.78 * (t**0.9)
    raw = np.clip(raw, 0.0, 1.0)
    return low_v + (high_v - low_v) * raw


with st.form("dashboard_form"):
    c1, c2, c3, c4 = st.columns([2, 1.5, 1.4, 1])
    raw_code = c1.text_input("股票代號（例：2368、3008、6227、7765）", value="3008")
    custom_start = c2.text_input("目前段落起始日（留空用預設）", value="")
    stage_override = c3.selectbox(
        "目前所在欄位",
        options=[0, 1, 2, 3, 4],
        format_func=lambda x: "預設／自動" if x == 0 else f"第 {x} 欄",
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
t2.caption("目前段落吃即時走勢；其餘三欄顯示先前時間與高低價，箭頭一律在數字前。")

code = raw_code.strip().upper().replace(".TW", "").replace(".TWO", "") or "3008"
scene = SCENES.get(code)
start_dt = custom_start.strip() or (scene[3] if scene else "2026-01-01")
fetch_dt = (pd.to_datetime(start_dt) - pd.DateOffset(months=36)).strftime("%Y-%m-%d")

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
    eps_v = eps_g = None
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
            gm = (
                (tbl["GrossProfit"] / tbl["Revenue"].replace(0, np.nan) * 100)
                .dropna()
                .tail(3)
            )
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
dates_idx = close.index
peak_pos = int(np.argmax(c_vals))
trough_pos = int(np.argmin(c_vals))
peak_p = float(c_vals[peak_pos])
trough_p = float(c_vals[trough_pos])
peak_d = dates_idx[peak_pos].strftime("%y/%m/%d")
trough_d = dates_idx[trough_pos].strftime("%y/%m/%d")
now_d = dates_idx[-1].strftime("%y/%m/%d")
drawdown_from_peak = (peak_p - now_p) / peak_p if peak_p > 0 else 0.0

if stage_override in (1, 2, 3, 4):
    stage = int(stage_override)
elif scene is not None:
    stage = int(scene[4])
else:
    stage = 1

fig_p = go.Figure()

for idx_st in range(1, 5):
    meta = STAGE_META[idx_st]
    x0, x1 = idx_st - 1, idx_st
    is_cur = idx_st == stage
    fig_p.add_vrect(
        x0=x0,
        x1=x1,
        fillcolor=meta["fill_active"] if is_cur else meta["fill"],
        layer="below",
        line_width=0,
    )
    if x0 > 0:
        fig_p.add_vline(x=x0, line_width=1, line_color="#1e293b")
    sub_html = "<br>".join(meta["lines"])
    badge = " · <b>目前</b>" if is_cur else ""
    fig_p.add_annotation(
        x=x0 + 0.04,
        y=1.09,
        text=f"<b>{meta['title']}{badge}</b><br><span style='font-size:11px;color:#e2e8f0'>{sub_html}</span>",
        showarrow=False,
        xanchor="left",
        yanchor="top",
        font=dict(color=meta["accent"], size=13),
        align="left",
    )

ref_map = REF_HISTORY.get(code, {})
stage_tags = []

for idx_st in range(1, 5):
    i = idx_st - 1
    x_seg = np.linspace(i + 0.07, i + 0.93, len(c_vals) if idx_st == stage else 36)

    if idx_st == stage:
        # 目前段落：使用現在即時資料
        seg_vals = c_vals
        lo, hi = float(np.min(seg_vals)), float(np.max(seg_vals))
        span = hi - lo if hi != lo else 1.0
        y_seg = 0.18 + 0.44 * ((seg_vals - lo) / span)
        date_strs = [d.strftime("%Y-%m-%d") for d in dates_idx]

        if show_ma_overlay:
            for p in plot_ma_periods:
                m_seg = ma_series[p].values.astype(float)
                y_m = 0.18 + 0.44 * np.clip((m_seg - lo) / span, 0.0, 1.0)
                fig_p.add_trace(
                    go.Scatter(
                        x=x_seg,
                        y=y_m,
                        mode="lines",
                        name=f"{p}MA",
                        line=dict(color=MA_COLORS[p], width=1.1),
                        opacity=0.65,
                        showlegend=(idx_st == 1),
                        customdata=np.column_stack([date_strs, m_seg]),
                        hovertemplate=f"%{{customdata[0]}} · {p}MA → %{{customdata[1]:.1f}}<extra></extra>",
                    )
                )

        fig_p.add_trace(
            go.Scatter(
                x=x_seg,
                y=y_seg,
                mode="lines",
                name="股價（現況）",
                line=dict(color="#facc15", width=2.6),
                customdata=np.column_stack([date_strs, seg_vals]),
                hovertemplate="%{customdata[0]} · 現況 → %{customdata[1]:.1f}<extra></extra>",
            )
        )

        fig_p.add_annotation(
            x=i + 0.50,
            y=0.72,
            text=f"現況 {dates_idx[0].strftime('%y/%m')}～{now_d}  ▲ {peak_p:.0f} / ▼ {trough_p:.0f}",
            showarrow=False,
            font=dict(color="#f8fafc", size=10.5),
            bgcolor="#0f172a",
            bordercolor="#facc15",
            borderwidth=1,
            borderpad=4,
        )
        fig_p.add_annotation(
            x=x_seg[peak_pos],
            y=min(0.67, float(y_seg[peak_pos]) + 0.045),
            text=f"{peak_d} ▲ {peak_p:.0f}",
            showarrow=False,
            font=dict(color="#fca5a5", size=10),
        )
        fig_p.add_annotation(
            x=x_seg[trough_pos],
            y=max(0.11, float(y_seg[trough_pos]) - 0.045),
            text=f"{trough_d} ▼ {trough_p:.0f}",
            showarrow=False,
            font=dict(color="#6ee7b7", size=10),
        )
        stage_tags.append(
            f"第{idx_st}欄(現況) {dates_idx[0].strftime('%y/%m')}～{now_d} ▲ {peak_p:.0f} / ▼ {trough_p:.0f}"
        )

        # B / A / C 情境
        b_px, a_px, c_px = (
            scene[:3] if scene else (now_p * 1.15, now_p, max(trough_p, now_p * 0.75))
        )
        b_pct, c_pct = (b_px / now_p - 1) * 100, (c_px / now_p - 1) * 100
        y_now = float(y_seg[-1])
        cur_x = float(x_seg[-1])
        x_fut = np.linspace(cur_x, min(i + 0.96, cur_x + 0.34), 20)
        yb = float(np.clip(y_now + b_pct / 100 * 0.35, 0.44, 0.76))
        ya = float(np.clip(y_now, 0.25, 0.64))
        yc = float(np.clip(y_now + c_pct / 100 * 0.35, 0.13, 0.42))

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
            text=f"現在 ({now_d}) → {now_p:.0f}",
            showarrow=False,
            font=dict(color="#090f1d", size=10.5),
            bgcolor="white",
            borderpad=3,
        )
        for y_t, col, dash_s, lbl, bg_c in [
            (yb, "#fb7185", "solid", f"B ▲ {b_px:.0f} ({b_pct:+.0f}%)", "#881337"),
            (ya, "#e2e8f0", "dash", f"A ─ {a_px:.0f} (持平)", "#1e293b"),
            (yc, "#34d399", "solid", f"C ▼ {c_px:.0f} ({c_pct:+.0f}%)", "#064e3b"),
        ]:
            fig_p.add_trace(
                go.Scatter(
                    x=x_fut,
                    y=np.linspace(y_now, y_t, len(x_fut)),
                    mode="lines",
                    showlegend=False,
                    line=dict(color=col, width=2.4, dash=dash_s),
                )
            )
            fig_p.add_annotation(
                x=min(3.96, x_fut[-1] + 0.02),
                y=y_t,
                text=lbl,
                showarrow=False,
                xanchor="left",
                font=dict(color="white", size=10),
                bgcolor=bg_c,
                bordercolor=col,
                borderwidth=1,
                borderpad=2.5,
            )
    else:
        # 其餘三欄：使用先前參考區間（若無字典則從 close_full 切一段歷史）
        if idx_st in ref_map:
            period_txt, hi_d, hi_v, lo_d, lo_v, shape = ref_map[idx_st]
            seg_vals = make_ref_curve(lo_v, hi_v, shape, len(x_seg))
        else:
            hist_splits = np.array_split(close_full.values.astype(float), 4)
            hist_dates = np.array_split(close_full.index, 4)
            seg_vals = hist_splits[i]
            x_seg = np.linspace(i + 0.07, i + 0.93, len(seg_vals))
            hi_i, lo_i = int(np.argmax(seg_vals)), int(np.argmin(seg_vals))
            hi_v, lo_v = float(seg_vals[hi_i]), float(seg_vals[lo_i])
            hi_d = hist_dates[i][hi_i].strftime("%y/%m")
            lo_d = hist_dates[i][lo_i].strftime("%y/%m")
            period_txt = f"{hist_dates[i][0].strftime('%y/%m')}～{hist_dates[i][-1].strftime('%y/%m')}"

        lo_s, hi_s = float(np.min(seg_vals)), float(np.max(seg_vals))
        span_s = hi_s - lo_s if hi_s != lo_s else 1.0
        y_seg = 0.18 + 0.42 * ((seg_vals - lo_s) / span_s)

        fig_p.add_trace(
            go.Scatter(
                x=x_seg,
                y=y_seg,
                mode="lines",
                name="先前循環" if i == 0 else None,
                showlegend=(i == 0 and stage != 1),
                line=dict(color="#94a3b8", width=2.0, dash="dot"),
                customdata=seg_vals,
                hovertemplate=f"{period_txt} · 先前價位 → %{{customdata:.1f}}<extra></extra>",
            )
        )
        fig_p.add_annotation(
            x=i + 0.50,
            y=0.72,
            text=f"先前 {period_txt}  ▲ {hi_v:.0f} / ▼ {lo_v:.0f}",
            showarrow=False,
            font=dict(color="#cbd5e1", size=10),
            bgcolor="#0f172a",
            bordercolor="#334155",
            borderwidth=1,
            borderpad=3.5,
        )
        fig_p.add_annotation(
            x=i + 0.50,
            y=0.64,
            text=f"高 {hi_d} ▲ {hi_v:.0f} · 低 {lo_d} ▼ {lo_v:.0f}",
            showarrow=False,
            font=dict(color="#94a3b8", size=9.5),
        )
        stage_tags.append(
            f"第{idx_st}欄(先前) {period_txt} ▲ {hi_v:.0f} / ▼ {lo_v:.0f}"
        )

# EPS 與本益比輔助線
x_eps = np.linspace(0.08, 3.92, 120)
if len(eps_s) >= 2:
    rec = eps_s.tail(6).values
    ei = np.interp(np.linspace(0, 1, len(x_eps)), np.linspace(0, 1, len(rec)), rec)
    en = (
        np.full_like(ei, 0.5)
        if ei.max() == ei.min()
        else (ei - ei.min()) / (ei.max() - ei.min())
    )
    y_eps = np.clip(0.10 + 0.14 * en, 0.08, 0.24)
else:
    y_eps = 0.10 + 0.10 * np.sin(np.linspace(0, np.pi, len(x_eps)))
y_pe = 0.09 + 0.12 * np.exp(-((x_eps - 1.8) ** 2) / 2.2)

fig_p.add_trace(
    go.Scatter(
        x=x_eps,
        y=y_eps,
        mode="lines",
        name="EPS",
        line=dict(color="#60a5fa", width=1.8, dash="dash"),
        opacity=0.8,
    )
)
fig_p.add_trace(
    go.Scatter(
        x=x_eps,
        y=y_pe,
        mode="lines",
        name="本益比",
        line=dict(color="#e879f9", width=1.8, dash="dot"),
        opacity=0.8,
    )
)

fig_p.update_layout(
    title=f"{code} {name}（線＋財＋數據）[{src}] · 現況 {now_d} → {now_p:.0f}",
    paper_bgcolor="#090f1d",
    plot_bgcolor="#090f1d",
    font=dict(color="#e2e8f0"),
    height=590,
    margin=dict(l=20, r=20, t=95, b=45),
    xaxis=dict(
        range=[0, 4],
        showgrid=False,
        tickvals=[0.5, 1.5, 2.5, 3.5],
        ticktext=[STAGE_META[k]["title"] for k in range(1, 5)],
    ),
    yaxis=dict(range=[0.02, 1.18], showticklabels=False, showgrid=False),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    dragmode="pan",
)

st.plotly_chart(
    fig_p,
    use_container_width=True,
    config={"scrollZoom": True, "displayModeBar": True, "responsive": True},
)

above = sum(1 for p in MA_PERIODS if now_p >= ma_now[p])
b_px, a_px, c_px = (
    scene[:3] if scene else (now_p * 1.15, now_p, max(trough_p, now_p * 0.75))
)

m1, m2, m3, m4 = st.columns(4)
m1.metric(f"{name} {code}", f"→ {now_p:.0f} 元", now_d)
m2.metric("本益比", pe_txt, yoy_txt)
m3.metric("近四季 EPS", eps_txt, f"毛利率 {margin_txt}")
m4.metric(
    STAGE_META[stage]["title"],
    f"回檔 {drawdown_from_peak * 100:.0f}%",
    f"高 {peak_d} ▲ {peak_p:.0f} / 站上 {above}/8",
)

pos_txt = scene[5] if scene else f"{STAGE_META[stage]['title']}（本益比 {pe_txt}）"
lack_txt = scene[6] if scene else "追蹤營收與毛利率確認"
watch_txt = scene[7] if scene else f"現況 → {now_p:.0f} 對照 B ▲ {b_px:.0f} / C ▼ {c_px:.0f}"

d1, d2, d3 = st.columns(3)
d1.info(f"**位置：{pos_txt}**\n\n{stage_tags[0]}｜{stage_tags[1]}")
d2.warning(f"**還缺：{lack_txt}**\n\n{stage_tags[2]}｜{stage_tags[3]}")
d3.success(f"**看點：{watch_txt}**\n\nEPS {eps_txt}｜B ▲ {b_px:.0f} / C ▼ {c_px:.0f}")
