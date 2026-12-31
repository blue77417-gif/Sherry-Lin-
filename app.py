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

st.set_page_config(page_title="線＋財＋數據＋MA", layout="wide")

st.markdown(
    """
    <style>
    label, .stMarkdown, .stCaption, [data-testid="stWidgetLabel"] p {
        font-size: 1.08rem !important;
    }
    input, select {
        font-size: 1.05rem !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_cjk_font():
    font_paths = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/System/Library/Fonts/PingFang.ttc",
    ]
    fp_path = next((p for p in font_paths if os.path.exists(p)), None)
    if fp_path:
        try:
            fm.fontManager.addfont(fp_path)
            prop = fm.FontProperties(fname=fp_path)
            plt.rcParams["font.family"] = prop.get_name()
            return prop
        except Exception:
            return None
    return None


fp = get_cjk_font()
plt.rcParams["axes.unicode_minus"] = False

# 僅作 API 失敗或離線時的備援字典
CN = {
    "2049": "上銀",
    "2330": "台積電",
    "2368": "金像電",
    "2454": "聯發科",
    "3008": "大立光",
    "4919": "新唐",
    "6227": "茂綸",
    "6263": "普萊德",
    "6446": "藥華藥",
    "6690": "安碁資訊",
    "7765": "中華資安",
    "7767": "仁大資訊",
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

META_HINTS = {
    "6227": {
        "pos_x": 2.95,
        "start": "2023-12-01",
        "seg_note": "經營項目參考（2026 上半年）",
        "segments": [
            ("軟體服務 約 6%", "毛利高，剛起步"),
            ("記憶體 6→14%", "需求旺，占比翻倍"),
            ("AI伺服器系統 14→22%", "量暴增，毛利低"),
            ("其他 約 58%", "半導體元件，毛利約 9%"),
        ],
    },
    "2368": {
        "pos_x": 2.55,
        "start": "2023-03-01",
        "seg_note": "經營項目參考（2026 第三季）",
        "segments": [
            ("網通 15→17%", "占比回升"),
            ("AI伺服器 >50%", "規格升級"),
            ("一般伺服器 <27%", "主要靠量"),
            ("筆電 10→3%", "占比縮小"),
        ],
    },
    "7765": {
        "pos_x": 2.85,
        "start": "2025-09-01",
        "seg_note": "經營項目參考（2026 前三季）",
        "segments": [
            ("自有產品 1.7%", "年增 21%"),
            ("專業服務 47%", "年增 4%"),
            ("資安商品 26%", "年增 83%"),
            ("上網資安 26%", "年增 7%"),
        ],
    },
    "3008": {
        "pos_x": 2.80,
        "start": "2026-01-01",
        "seg_note": "經營項目參考（11 月）",
        "segments": [
            ("CPO 光通訊", "認證中，等 2027"),
            ("可變光圈鏡頭", "良率待拉升"),
            ("千萬畫素鏡頭 70~80%", "成熟主力"),
            ("其他鏡頭 10~30%", "低階為主"),
        ],
    },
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


@st.cache_data(ttl=86400, show_spinner=False)
def load_stock_name_map() -> dict:
    name_map = {}
    try:
        params = {"dataset": "TaiwanStockInfo"}
        if FINMIND_TOKEN:
            params["token"] = FINMIND_TOKEN
        resp = requests.get(
            "https://api.finmindtrade.com/api/v4/data", params=params, timeout=15
        )
        for r in resp.json().get("data", []):
            sid = str(r.get("stock_id", "")).strip().upper()
            sname = str(r.get("stock_name", "")).strip()
            if sid and sname:
                name_map[sid] = sname
    except Exception:
        pass
    return name_map


@st.cache_data(ttl=86400, show_spinner=False)
def fetch_yf_en_name(code: str, suffix: str) -> str:
    suffixes = [suffix] if suffix in (".TW", ".TWO") else [".TW", ".TWO"]
    for sfx in suffixes:
        try:
            t = yf.Ticker(code + sfx)
            info = getattr(t, "fast_info", None)
            info_dict = t.info or {}
            sname = (
                info_dict.get("shortName")
                or info_dict.get("longName")
                or (info.get("symbol") if isinstance(info, dict) else "")
                or ""
            ).strip()
            if sname:
                return f"{code}{sfx} · {sname}"
        except Exception:
            pass
    mkt = suffix if suffix in (".TW", ".TWO") else ""
    return f"{code}{mkt}" if mkt else code


def resolve_stock_name(code: str, suffix: str = "") -> tuple[str, str]:
    name_map = load_stock_name_map()
    zh_name = name_map.get(code) or CN.get(code, code)
    en_tag = fetch_yf_en_name(code, suffix)
    return zh_name, en_tag


@st.cache_data(ttl=600, show_spinner=False)
def load_price(code: str, fetch_dt: str):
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
                return hist, suffix
        except Exception:
            pass

    px = fm_get(code, "TaiwanStockPrice", fetch_dt)
    if not px.empty and {"date", "close"} <= set(px.columns):
        s = pd.Series(
            pd.to_numeric(px["close"], errors="coerce").values, index=to_naive(px["date"])
        ).dropna()
        s = s[~s.index.duplicated(keep="last")].sort_index()
        if len(s) >= 2:
            return s, "FinMind"

    idx = pd.date_range(fetch_dt, periods=120, freq="B")
    return pd.Series(np.linspace(90, 130, len(idx)), index=idx), "備援線"


def get_stage_sub(stage: int, bias65: float, above_cnt: int, now_p: float, ma260: float) -> str:
    if stage == 1:
        if bias65 < 0.05:
            return "一之一（剛突破）"
        if bias65 <= 0.12:
            return "一之二（趨勢成形）"
        return "一之三（短線過熱）"
    if stage == 2:
        return "二之一（多頭架構擴散）" if above_cnt < 8 else "二之二（全均線發散）"
    if stage == 3:
        return "三之一（高檔乖離過大）" if bias65 > 0.10 else "三之二（頭部背離確認）"
    return "四之一（有效破線）" if now_p < ma260 else "四之二（區間弱勢整理）"


def classify_stage(now_p, ma_now, above_cnt, yoy_v, eps_v, eps_g, pe_v, pe_chg, p_chg):
    ma65 = ma_now[65]
    ma260 = ma_now[260]
    bias65 = (now_p / ma65 - 1) if ma65 > 0 else 0.0
    ma_bull = (above_cnt >= 7) and (ma65 >= ma260)

    eps_up = (eps_v is not None) and (eps_v > 0) and (eps_g is not None) and (eps_g >= 0.15)
    rev_surge = (yoy_v is not None) and (yoy_v >= 0.25)

    if (eps_v is not None and eps_v < 0) or (
        not eps_up and (rev_surge or p_chg >= 0.45) and above_cnt >= 5
    ):
        stage, base_label, reason = 1, "初升段（題材/估值先行）", "營收或價格先動，獲利尚未全面兌現。"
    elif eps_up and (pe_chg is None or pe_chg >= -0.15):
        stage, base_label, reason = 2, "主升段（雙引擎）", "獲利動能與估值同步向上。"
    elif ma_bull and (rev_surge or (eps_v is not None and eps_v > 0)):
        stage, base_label, reason = 2, "主升段（均線/營收共振）", "站穩多數均線且基本面維持擴張。"
    elif eps_up and pe_chg is not None and pe_chg < -0.15:
        stage, base_label, reason = 3, "末升段（估值壓縮）", "獲利仍在高檔，但本益比開始修正。"
    elif above_cnt <= 3 or (now_p < ma260 and bias65 < -0.05):
        stage, base_label, reason = 4, "空頭／整理觀察", "均線結構偏弱，先看止跌與量縮打底。"
    else:
        stage = 1 if bias65 >= 0.15 else 4
        base_label = "待核對（財報缺漏防呆）"
        reason = "部分季報/PE 缺漏，避免直接塞入空頭。"

    sub = get_stage_sub(stage, bias65, above_cnt, now_p, ma260)
    return stage, f"{base_label} · {sub}", reason


# --- 即時輸入列 ---
c1, c2, c3, c4, c5 = st.columns([2.0, 1.2, 1.4, 1.4, 1.1])
raw_code = c1.text_input("股票代號（輸入後按 Enter 立刻出圖）", value="7767")
custom_start = c2.text_input("起始日", value="")

code = raw_code.strip().upper().replace(".TW", "").replace(".TWO", "") or "7767"
hint = META_HINTS.get(code, {})
default_pos = float(hint.get("pos_x", 2.60))

if st.session_state.get("last_code") != code:
    st.session_state["last_code"] = code
    st.session_state["pos_x"] = default_pos

pos_x = c3.slider("階段內位置", 0.95, 3.20, step=0.05, key="pos_x")
ma_mode = c4.selectbox("均線 (MA)", ["全部 8 條", "65 / 260", "不顯示"], index=0)
show_factors = c5.checkbox("EPS/PE線", value=True)

plot_ma_periods = (
    MA_PERIODS if ma_mode == "全部 8 條" else ([65, 260] if ma_mode == "65 / 260" else [])
)

start_dt = custom_start.strip() or hint.get("start", "2024-06-01")
fetch_dt = (pd.to_datetime(start_dt) - pd.DateOffset(months=36)).strftime("%Y-%m-%d")

with st.spinner(f"載入 {code} 中..."):
    close_full, src = load_price(code, fetch_dt)
    name, en_tag = resolve_stock_name(code, src)
    header_main = f"{code} {name}" if name != code else code
    badge_txt = header_main

    ma_full = {p: close_full.rolling(p, min_periods=1).mean() for p in MA_PERIODS}

    close = close_full[close_full.index >= pd.to_datetime(start_dt).normalize()]
    if len(close) < 2:
        close = close_full
    ma_series = {p: ma_full[p].reindex(close.index).ffill() for p in MA_PERIODS}

    now_p = float(close.iloc[-1])
    ma_now = {p: float(ma_series[p].iloc[-1]) for p in MA_PERIODS}
    above_cnt = sum(1 for p in MA_PERIODS if now_p >= ma_now[p])
    as_of = close.index[-1].strftime("%m/%d")
    p_chg = float(close.iloc[-1] / close.iloc[0] - 1)

    yoy_txt, yoy_v = "營收年增 --", None
    rev = fm_get(code, "TaiwanStockMonthRevenue", fetch_dt)
    if not rev.empty and {"revenue_year", "revenue_month", "revenue"} <= set(rev.columns):
        rev = rev.copy()
        for col in ("revenue_year", "revenue_month", "revenue"):
            rev[col] = pd.to_numeric(rev[col], errors="coerce")
        rev = rev.dropna().sort_values(["revenue_year", "revenue_month"])
        if not rev.empty:
            last_r = rev.iloc[-1]
            yr, mo = int(last_r["revenue_year"]), int(last_r["revenue_month"])
            prev = rev[(rev["revenue_year"] == yr - 1) & (rev["revenue_month"] == mo)]
            if not prev.empty and float(prev.iloc[-1]["revenue"]) > 0:
                yoy_v = float(last_r["revenue"]) / float(prev.iloc[-1]["revenue"]) - 1
                yoy_txt = f"{mo}月營收 年增{yoy_v * 100:+.0f}%"

    margin_txt, ocf_txt = "毛利率 --", "營業現金流 --"
    eps_v, eps_g, eps_txt = None, None, "近四季 EPS --"
    fin = fm_get(code, "TaiwanStockFinancialStatements", fetch_dt)
    if not fin.empty and {"date", "type", "value"} <= set(fin.columns):
        tbl = fin.sort_values("date").pivot_table(
            index="date", columns="type", values="value", aggfunc="last"
        )
        if {"GrossProfit", "Revenue"} <= set(tbl.columns):
            gm = (
                pd.to_numeric(tbl["GrossProfit"], errors="coerce")
                / pd.to_numeric(tbl["Revenue"], errors="coerce").replace(0, np.nan)
                * 100
            ).dropna().tail(3)
            if len(gm) >= 2:
                arrow = "▲" if gm.iloc[-1] >= gm.iloc[-2] else "▼"
                margin_txt = "毛利率 " + "→".join(f"{x:.1f}" for x in gm.values) + f"% {arrow}"
        if "EPS" in tbl.columns:
            eps_q = pd.to_numeric(tbl["EPS"], errors="coerce").dropna()
            eps_t4 = eps_q.rolling(4).sum().dropna()
            if not eps_t4.empty:
                eps_v = float(eps_t4.iloc[-1])
                eps_txt = f"近四季 EPS {eps_v:.1f} 元"
            if len(eps_t4) >= 5 and eps_t4.iloc[-5] > 0:
                eps_g = float(eps_t4.iloc[-1] / eps_t4.iloc[-5] - 1)
        for k in ("CashFlowsFromOperatingActivities", "OperatingCashFlow"):
            if k in tbl.columns:
                ocf = pd.to_numeric(tbl[k], errors="coerce").dropna()
                if not ocf.empty:
                    ocf_txt = f"前季營業現金 {float(ocf.iloc[-1]) / 1e8:+.1f} 億"
                break

    pe_v, pe_chg, pe_txt = None, None, "本益比 --"
    per = fm_get(code, "TaiwanStockPER", fetch_dt)
    if not per.empty and {"date", "PER"} <= set(per.columns):
        pe_s = per.groupby(per["date"].astype(str).str[:7])["PER"].last()
        pe_s = pd.to_numeric(pe_s, errors="coerce").dropna()
        pe_s = pe_s[pe_s > 0]
        if not pe_s.empty:
            pe_v = float(pe_s.iloc[-1])
            pe_txt = f"本益比 {pe_v:.1f} 倍"
        if len(pe_s) >= 7 and pe_s.iloc[-7] > 0:
            pe_chg = float(pe_s.iloc[-1] / pe_s.iloc[-7] - 1)

stage, stage_label, stage_reason = classify_stage(
    now_p, ma_now, above_cnt, yoy_v, eps_v, eps_g, pe_v, pe_chg, p_chg
)

# --- 主圖 ---
bg = "#070b14"
fig = plt.figure(figsize=(17.0, 12.4), facecolor=bg)

fig.text(0.03, 0.946, header_main, color="#facc15", fontsize=31, fontweight="bold", fontproperties=fp)
fig.text(0.03, 0.916, f"{en_tag}  ｜  （線+財+數據）", color="#cbd5e1", fontsize=15.5, fontproperties=fp)

x_leg = 0.455
for p in MA_PERIODS:
    active = p in plot_ma_periods
    fig.text(
        x_leg,
        0.952,
        f"{p}MA",
        color=MA_COLORS[p],
        alpha=1.0 if active else 0.25,
        fontsize=12.2,
        fontweight="bold" if p in (65, 260) else "normal",
        fontproperties=fp,
    )
    x_leg += 0.048
fig.text(0.965, 0.950, f"MA {above_cnt}/8 [{src}]", color="#94a3b8", fontsize=12.5, ha="right", fontproperties=fp)

ax = fig.add_axes([0.03, 0.415, 0.935, 0.490], facecolor=bg)
ax.set_xlim(0, 4)
ax.set_ylim(0, 1.05)
for sp in ["top", "right"]:
    ax.spines[sp].set_visible(False)
for sp in ["left", "bottom"]:
    ax.spines[sp].set_color("#334155")
ax.set_yticks([0])
ax.set_yticklabels(["0"], color="#94a3b8", fontsize=12)

stage_defs = [
    ("① 初升段", "需求來了，\n供給不足，\n本益比先拉", "#14b8a6"),
    ("② 主升段", "供給小量增加，\nEPS開始增長，\n本益比維持在高檔往上推", "#f43f5e"),
    ("③ 末升段", "供給大量出爐，\nEPS跳升，\n本益比下滑", "#3b82f6"),
    ("④ 空頭", "供需已經平衡，\n獲利持平或下滑，\n本益比繼續下滑", "#a855f7"),
]
for i, (title, desc, col) in enumerate(stage_defs):
    ax.axvspan(i, i + 1, color=col, alpha=0.22 if i + 1 == stage else 0.09)
    if i:
        ax.axvline(i, color="#1e293b", lw=1.2)
    ax.text(i + 0.03, 0.99, title, color="white", fontsize=19.5, fontweight="bold", va="top", fontproperties=fp)
    ax.text(i + 0.03, 0.87, desc, color="#e2e8f0", fontsize=13.5, va="top", linespacing=1.35, fontproperties=fp)

stage_left, stage_right = float(stage - 1), float(stage)
ratio_x = float(np.clip((pos_x - 0.95) / (3.20 - 0.95), 0.0, 1.0))
cur_x = stage_left + 0.14 + 0.56 * ratio_x

c_vals = close.values.astype(float)
sm = pd.Series(c_vals).ffill().bfill().rolling(5, min_periods=1, center=True).mean().values
lo, hi = np.quantile(sm, 0.01), np.quantile(sm, 0.99)
span = hi - lo if hi != lo else 1.0
x_c = np.linspace(max(0.03, stage_left - 0.85), cur_x, len(c_vals))
y_c = 0.25 + 0.42 * np.clip((sm - lo) / span, 0, 1)

for p in plot_ma_periods:
    m_vals = ma_series[p].values.astype(float)
    y_m = 0.25 + 0.42 * np.clip((m_vals - lo) / span, 0, 1)
    lw = 1.8 if p in (65, 260) else 1.15
    alpha = 0.92 if p in (13, 55, 65, 144, 260) else 0.65
    ax.plot(x_c, y_m, color=MA_COLORS[p], lw=lw, alpha=alpha, zorder=3)

ax.plot(x_c, y_c, color="#facc15", lw=2.5, zorder=5)

# 粉紅＝EPS 示意線、藍＝PE 示意線，尾端直接印標籤避免混淆
EPS_COL = "#e879f9"
PE_COL = "#38bdf8"
eps_y = 0.085
pe_y = 0.160

if show_factors:
    t_lin = np.linspace(0, 1, len(c_vals))
    eps_curve = 0.075 + 0.045 * np.sin(t_lin * np.pi * 0.9) + 0.015 * t_lin
    pe_curve = 0.155 + 0.045 * np.sin(t_lin * np.pi * 1.1) + 0.015 * (1 - t_lin)
    ax.plot(x_c, eps_curve, color=EPS_COL, lw=1.7, ls="-.", alpha=0.90, zorder=4)
    ax.plot(x_c, pe_curve, color=PE_COL, lw=1.8, ls=":", alpha=0.92, zorder=4)
    eps_y = float(eps_curve[-1])
    pe_y = float(pe_curve[-1])

hi_i = int(np.argmax(sm))
ax.scatter([x_c[hi_i]], [y_c[hi_i]], color="#f43f5e", s=55, zorder=6)
ax.text(x_c[hi_i], min(0.76, y_c[hi_i] + 0.08), f"最高 {sm[hi_i]:.1f}\n▼", color="#fb7185", fontsize=12, fontweight="bold", ha="center", fontproperties=fp)

y_now = float(y_c[-1])
ax.axvline(cur_x, ymin=0.05, ymax=0.75, color="#e2e8f0", ls=":", lw=1.6)
ax.scatter([cur_x], [y_now], s=120, facecolor="#facc15", edgecolor="white", lw=2, zorder=7)
ax.text(
    cur_x, 0.77, "現在位置", color="#070b14", fontsize=12.5, fontweight="bold", ha="center", fontproperties=fp,
    bbox=dict(boxstyle="square,pad=0.24", facecolor="white", edgecolor="none"),
)
ax.text(cur_x - 0.02, y_now + 0.04, f"現在 {now_p:.0f}", color="white", fontsize=13, fontweight="bold", ha="right", fontproperties=fp)

if eps_v is not None:
    ax.scatter([cur_x], [eps_y], color=EPS_COL, s=55, zorder=6)
    ax.text(cur_x + 0.02, eps_y, f"EPS {eps_v:.1f} 元（粉線）", color="#f0abfc", fontsize=11.5, fontweight="bold", va="center", fontproperties=fp)
if pe_v is not None:
    ax.scatter([cur_x], [pe_y], color=PE_COL, s=55, zorder=6)
    ax.text(cur_x + 0.02, pe_y, f"PE {pe_v:.1f} 倍（藍線）", color="#7dd3fc", fontsize=11.5, fontweight="bold", va="center", fontproperties=fp)

b_px = max(now_p * 1.15, ma_now[65] * 1.35)
a_px = now_p
c_px = min(now_p * 0.88, max(ma_now[65], now_p * 0.80))
if c_px >= a_px:
    c_px = a_px * 0.90
b_pct = (b_px / now_p - 1) * 100
c_pct = (c_px / now_p - 1) * 100
x_fut = np.linspace(cur_x, min(stage_right - 0.06, cur_x + 0.28), 25)
yb = float(np.clip(y_now + b_pct / 100 * 0.45, 0.46, 0.72))
yc = float(np.clip(y_now + c_pct / 100 * 0.45, 0.20, 0.42))
ax.plot(x_fut, np.linspace(y_now, yb, len(x_fut)), color="#f43f5e", lw=2.4, zorder=8)
ax.plot(x_fut, np.linspace(y_now, y_now, len(x_fut)), color="#e2e8f0", lw=1.9, ls="--", zorder=8)
ax.plot(x_fut, np.linspace(y_now, yc, len(x_fut)), color="#22c55e", lw=2.4, ls="--", zorder=8)

tx = min(stage_right - 0.02, x_fut[-1] + 0.02)
for y_t, txt, fg_c, bg_c in [
    (yb, f"B {b_px:.0f} ▲{abs(b_pct):.0f}%", "white", "#9f1239"),
    (y_now, f"A {a_px:.0f} 持平", "#f8fafc", "#334155"),
    (yc, f"C {c_px:.0f} ▼{abs(c_pct):.0f}%", "#bbf7d0", "#14532d"),
]:
    ax.text(
        tx, y_t, txt, color=fg_c, fontsize=11.5, fontweight="bold", ha="left", va="center", fontproperties=fp,
        bbox=dict(boxstyle="round,pad=0.22", facecolor=bg_c, edgecolor="none"),
    )

ax.set_xticks([0.05, 1.05, 2.05, 3.05])
ax.set_xticklabels([close.index[0].strftime("%Y/%m"), "", "", close.index[-1].strftime("%Y/%m")], color="#94a3b8", fontsize=11.5)

bar_l = fig.add_axes([0.23, 0.370, 0.24, 0.034], facecolor="#e11d48")
bar_r = fig.add_axes([0.54, 0.370, 0.24, 0.034], facecolor="#6366f1")
for b_ax, txt in [(bar_l, "超額報酬"), (bar_r, "出貨量增")]:
    b_ax.set_xticks([])
    b_ax.set_yticks([])
    for sp in b_ax.spines.values():
        sp.set_visible(False)
    b_ax.text(0.5, 0.5, txt, color="white", fontsize=14, fontweight="bold", ha="center", va="center", fontproperties=fp)
fig.text(0.51, 0.346, hint.get("seg_note", "經營項目各在哪一段（依代號補充）"), color="#94a3b8", fontsize=11.5, ha="center", fontproperties=fp)

segments = hint.get(
    "segments",
    [
        ("主力業務 1", "待填入營收占比"),
        ("主力業務 2", "待填入營收占比"),
        ("主力業務 3", "待填入營收占比"),
        ("其他業務", "待填入營收占比"),
    ],
)
for i, (s_title, s_sub) in enumerate(segments[:4]):
    box = fig.add_axes([0.03 + i * 0.235, 0.272, 0.228, 0.068], facecolor="#0f172a")
    box.set_xticks([])
    box.set_yticks([])
    for sp in box.spines.values():
        sp.set_color("#1e293b")
    box.text(0.04, 0.68, s_title, color="#38bdf8" if i == 0 else "#f8fafc", fontsize=13, fontweight="bold", va="center", fontproperties=fp)
    box.text(0.04, 0.28, s_sub, color="#94a3b8", fontsize=11.5, va="center", fontproperties=fp)

sum_box = fig.add_axes([0.03, 0.182, 0.935, 0.080], facecolor="#0b1220")
sum_box.set_xticks([])
sum_box.set_yticks([])
for sp in sum_box.spines.values():
    sp.set_color("#1e293b")
sum_box.text(0.015, 0.68, badge_txt, color="white", fontsize=14.5, fontweight="bold", va="center", fontproperties=fp)
sum_box.text(0.015, 0.28, f"股價 {now_p:.0f} 元 ({as_of})｜MA {above_cnt}/8", color="#94a3b8", fontsize=11.5, va="center", fontproperties=fp)
sum_box.text(0.24, 0.68, yoy_txt, color="#e2e8f0", fontsize=13, fontweight="bold", va="center", fontproperties=fp)
sum_box.text(0.24, 0.28, pe_txt, color="#7dd3fc", fontsize=12, va="center", fontproperties=fp)
sum_box.text(0.43, 0.68, margin_txt, color="#e2e8f0", fontsize=13, fontweight="bold", va="center", fontproperties=fp)
sum_box.text(0.43, 0.28, ocf_txt, color="#cbd5e1", fontsize=12, va="center", fontproperties=fp)
sum_box.text(0.70, 0.68, eps_txt, color="#f0abfc", fontsize=13, fontweight="bold", va="center", fontproperties=fp)
sum_box.text(0.70, 0.28, f"65MA {ma_now[65]:.1f} / 260MA {ma_now[260]:.1f}", color="#94a3b8", fontsize=11.5, va="center", fontproperties=fp)

bias65_pct = (now_p / ma_now[65] - 1) * 100 if ma_now[65] > 0 else 0.0
thesis = (
    (f"位置：{stage_label}", stage_reason),
    ("還缺：乖離與財報驗證", f"距 65MA {bias65_pct:+.0f}%，留意回測"),
    ("看點：風控與量能", f"參考支撐 {c_px:.0f} / 壓力 {b_px:.0f}"),
)
for i, ((th, tb), col) in enumerate(zip(thesis, ["#2dd4bf", "#f43f5e", "#facc15"])):
    tbox = fig.add_axes([0.03 + i * 0.315, 0.042, 0.305, 0.122], facecolor="#0f172a")
    tbox.set_xticks([])
    tbox.set_yticks([])
    for sp in tbox.spines.values():
        sp.set_visible(False)
    tbox.axvline(0.012, color=col, lw=4.5)
    tbox.text(0.04, 0.70, th, color=col, fontsize=15, fontweight="bold", va="center", fontproperties=fp)
    tbox.text(0.04, 0.30, tb, color="#cbd5e1", fontsize=12.8, va="center", fontproperties=fp)

st.pyplot(fig, use_container_width=True, clear_figure=True)

# --- 底部滿版放大看 MA ---
st.divider()
z_col1, z_col2 = st.columns([3.5, 1.5])
z_col1.subheader(f"🔍 滿版放大 MA — {badge_txt}（站上 {above_cnt}/8）")
show_zoom = z_col2.checkbox("顯示滿版放大圖", value=True, key="show_zoom_full")

if show_zoom:
    fig_z, ax_z = plt.subplots(figsize=(17.0, 6.6), facecolor=bg)
    ax_z.set_facecolor(bg)
    x_idx = np.arange(len(close))
    c_arr = close.values.astype(float)

    for p in plot_ma_periods:
        lw = 2.0 if p in (65, 260) else 1.35
        ax_z.plot(x_idx, ma_series[p].values.astype(float), color=MA_COLORS[p], lw=lw, alpha=0.92, label=f"{p}MA")
    ax_z.plot(x_idx, c_arr, color="#facc15", lw=2.5, zorder=5, label="股價")
    ax_z.scatter([len(close) - 1], [now_p], color="#facc15", edgecolor="white", s=95, zorder=6)

    tick_pos = np.linspace(0, len(close) - 1, 6, dtype=int)
    ax_z.set_xticks(tick_pos)
    ax_z.set_xticklabels([close.index[i].strftime("%y/%m/%d") for i in tick_pos], color="#94a3b8", fontsize=11.5)
    ax_z.tick_params(axis="y", colors="#94a3b8", labelsize=11.5)
    ax_z.grid(True, alpha=0.18, color="#475569")
    for sp in ["top", "right"]:
        ax_z.spines[sp].set_visible(False)
    for sp in ["left", "bottom"]:
        ax_z.spines[sp].set_color("#334155")

    leg = ax_z.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=11.5, facecolor="#0f172a", edgecolor="#334155")
    for txt in leg.get_texts():
        txt.set_color("#e2e8f0")
        if fp is not None:
            txt.set_fontproperties(fp)

    st.pyplot(fig_z, use_container_width=True, clear_figure=True, bbox_inches="tight")
# ================= Stage 1 / Stage 2 精簡獨立版（s2_lite_v1｜接在 app.py 最下方） =================
import io
from concurrent.futures import ThreadPoolExecutor, as_completed

S1_MA_PERIODS = [13, 34, 55, 65, 144, 233, 260, 377]
S1_TOKEN = st.secrets.get("FINMIND_TOKEN", "") if hasattr(st, "secrets") else ""
LITE_NS = "s2_lite_v1"


def _lk(name: str) -> str:
    return f"{LITE_NS}_{name}"


def _fig_to_png(fig_obj, dpi: int = 180) -> bytes:
    buf = io.BytesIO()
    fig_obj.savefig(buf, format="png", dpi=dpi, facecolor=fig_obj.get_facecolor(), bbox_inches="tight")
    buf.seek(0)
    return buf.getvalue()


@st.cache_data(ttl=86400, show_spinner=False)
def s1_load_pool(include_etf: bool = False) -> tuple[dict[str, dict], str]:
    params = {"dataset": "TaiwanStockInfo"}
    if S1_TOKEN:
        params["token"] = S1_TOKEN
    rows = []
    try:
        r = requests.get("https://api.finmindtrade.com/api/v4/data", params=params, timeout=25)
        if r.ok:
            payload = r.json()
            rows = payload.get("data") or [] if isinstance(payload, dict) else []
    except Exception:
        rows = []

    pool = {}
    for item in rows:
        if not isinstance(item, dict):
            continue
        sid = str(item.get("stock_id", "")).strip().upper()
        name_s = str(item.get("stock_name", "")).strip()
        raw_t = str(item.get("type", "")).strip().upper()
        if raw_t in ("TWSE", "上市"):
            mkt, sfx, mkt_zh = "TWSE", ".TW", "上市"
        elif raw_t in ("TPEX", "上櫃"):
            mkt, sfx, mkt_zh = "TPEX", ".TWO", "上櫃"
        else:
            continue
        if not sid or not name_s:
            continue
        if (sid.isdigit() and len(sid) == 4 and not sid.startswith("00")) or (include_etf and sid.startswith("00")):
            pool[sid] = {"name": name_s, "market": mkt, "market_zh": mkt_zh, "suffix": sfx}

    if not pool:
        for sid, name_s in CN.items():
            pool[sid] = {"name": name_s, "market": "TWSE", "market_zh": "上市", "suffix": ".TW"}
        return pool, "備援清單"
    return pool, f"完整清單 ({len(pool)} 檔)"


@st.cache_data(ttl=600, show_spinner=False)
def s1_load_close(code_s: str, start_dt_s: str, pref_sfx: str = ""):
    order = [pref_sfx] if pref_sfx in (".TW", ".TWO") else []
    for s in (".TW", ".TWO"):
        if s not in order:
            order.append(s)
    for sfx in order:
        try:
            df_h = yf.Ticker(code_s + sfx).history(start=start_dt_s, auto_adjust=True)
            if isinstance(df_h, pd.DataFrame) and not df_h.empty and "Close" in df_h:
                s = df_h["Close"].dropna()
                s.index = to_naive(s.index)
                s = s[~s.index.duplicated(keep="last")].sort_index()
                if len(s) >= 2:
                    return s, sfx
        except Exception:
            pass
    return pd.Series(dtype=float), ""


def s1_classify_simple(now_p_v, ma65_v, ma260_v, above_v, bias_pct):
    if above_v >= 6 and now_p_v >= ma65_v and ma65_v >= ma260_v:
        return 2, "主升段"
    if above_v >= 4 and bias_pct >= -8:
        return 1, "初升段"
    return 4, "整理/空頭"


def s1_screen_batch(pool, workers, stages, min_bias, max_bias, progress_cb=None):
    codes = list(pool.keys())
    start_dt_s = (pd.Timestamp.today() - pd.Timedelta(days=600)).strftime("%Y-%m-%d")
    rows, done = [], 0

    def _job(code_s):
        meta = pool[code_s]
        s, src = s1_load_close(code_s, start_dt_s, meta["suffix"])
        if s.empty or len(s) < 70:
            return None
        now_p_v = float(s.iloc[-1])
        ma65_v = float(s.rolling(65, min_periods=1).mean().iloc[-1])
        ma260_v = float(s.rolling(260, min_periods=1).mean().iloc[-1])
        above_v = sum(1 for p in S1_MA_PERIODS if now_p_v >= float(s.rolling(p, min_periods=1).mean().iloc[-1]))
        bias_pct = (now_p_v / ma65_v - 1) * 100 if ma65_v > 0 else 0.0
        stage_v, label_v = s1_classify_simple(now_p_v, ma65_v, ma260_v, above_v, bias_pct)
        if stage_v not in stages or not (min_bias <= bias_pct <= max_bias):
            return None
        return {
            "階段": f"Stage {stage_v}",
            "子階段": label_v,
            "代號": code_s,
            "名稱": meta["name"],
            "市場": meta["market_zh"],
            "現價": round(now_p_v, 2),
            "MA站數": f"{above_v}/8",
            "65MA乖離%": round(bias_pct, 1),
            "來源": src or meta["suffix"],
        }

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_job, c): c for c in codes}
        for f in as_completed(futs):
            done += 1
            if progress_cb and (done % 20 == 0 or done == len(codes)):
                progress_cb(done, len(codes))
            try:
                r = f.result()
            except Exception:
                r = None
            if r:
                rows.append(r)

    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(["階段", "65MA乖離%", "代號"]).reset_index(drop=True)


def render_stock_suite_lite(code_s: str, pref_suffix: str = "", ma_mode_val: str = "全部 8 條", key_prefix: str = "s1"):
    code_s = str(code_s).strip().upper().replace(".TW", "").replace(".TWO", "")
    if not code_s:
        return
    fetch_s = (pd.Timestamp.today() - pd.Timedelta(days=600)).strftime("%Y-%m-%d")
    close_s, src_s = s1_load_close(code_s, fetch_s, pref_suffix)
    if close_s.empty:
        st.warning(f"{code_s} 查無價格資料")
        return

    ma_s = {p: close_s.rolling(p, min_periods=1).mean() for p in S1_MA_PERIODS}
    now_p = float(close_s.iloc[-1])
    above_cnt = sum(1 for p in S1_MA_PERIODS if now_p >= float(ma_s[p].iloc[-1]))
    plot_ma = S1_MA_PERIODS if ma_mode_val == "全部 8 條" else ([65, 260] if ma_mode_val == "65 / 260" else [])

    fig, ax = plt.subplots(figsize=(15.0, 5.6), facecolor="#070b14")
    ax.set_facecolor("#070b14")
    x = np.arange(len(close_s))
    for p in plot_ma:
        ax.plot(x, ma_s[p].values.astype(float), color=MA_COLORS.get(p, "#94a3b8"), lw=1.35, label=f"{p}MA")
    ax.plot(x, close_s.values.astype(float), color="#facc15", lw=2.3, label="股價")
    ax.set_title(f"{code_s}｜MA {above_cnt}/8 [{src_s}]", color="#facc15", fontproperties=fp)
    ax.tick_params(colors="#94a3b8")
    ax.legend(loc="upper left", facecolor="#0f172a", edgecolor="#334155")

    png_bytes = _fig_to_png(fig, dpi=180)
    st.pyplot(fig, use_container_width=True, clear_figure=True)
    st.download_button(f"下載 {code_s} PNG", data=png_bytes, file_name=f"{code_s}_s1s2.png", mime="image/png", key=_lk(f"{key_prefix}_dl_{code_s}"))

    cols = st.columns(3)
    for idx, p in enumerate((65, 144, 260)):
        cur_v = float(ma_s[p].iloc[-1])
        prev_v = float(ma_s[p].iloc[-2]) if len(ma_s[p]) >= 2 else cur_v
        arrow = "⬆️" if cur_v > prev_v else ("⬇️" if cur_v < prev_v else "➡️")
        mark = "✅" if now_p >= cur_v else "❌"
        bias = (now_p / cur_v - 1) * 100 if cur_v > 0 else 0.0
        cols[idx].markdown(f"**{p}MA**：{mark} `{cur_v:.2f}` {arrow} (`{bias:+.1f}%`)")

    with st.expander("8 條 MA 橫向明細", expanded=False):
        row = {}
        for p in S1_MA_PERIODS:
            cur_v = float(ma_s[p].iloc[-1])
            prev_v = float(ma_s[p].iloc[-2]) if len(ma_s[p]) >= 2 else cur_v
            arrow = "⬆️" if cur_v > prev_v else ("⬇️" if cur_v < prev_v else "➡️")
            mark = "✅" if now_p >= cur_v else "❌"
            bias = (now_p / cur_v - 1) * 100 if cur_v > 0 else 0.0
            row[f"{p}MA"] = f"{mark} {cur_v:.1f} {arrow} ({bias:+.1f}%)"
        st.dataframe(pd.DataFrame([row]), use_container_width=True, hide_index=True)


st.divider()
st.header("S1 / S2 精簡掃描器")
st.session_state.setdefault(_lk("offset"), 0)

c1, c2, c3 = st.columns(3)
inc_etf = c1.toggle("包含 ETF", value=False, key=_lk("etf"))
workers = c2.slider("併發數", 1, 6, 3, key=_lk("workers"))
target = c3.radio("目標", ["Stage 1", "Stage 2", "S1 + S2"], horizontal=True, key=_lk("target"))

bias_min, bias_max = st.slider("65MA 乖離%", -20.0, 40.0, (-8.0, 25.0), key=_lk("bias"))
pool, pool_msg = s1_load_pool(inc_etf)
total_n = len(pool)
offset = int(st.session_state[_lk("offset")]) % max(1, total_n)
batch_n = 300
sub_pool = dict(list(pool.items())[offset : offset + batch_n])
st.caption(f"{pool_msg}｜本批 {offset} ～ {offset + len(sub_pool)}")

b1, b2, b3 = st.columns(3)
run_btn = b1.button("掃描本批", key=_lk("run"))
next_btn = b2.button("下一批 (+300)", key=_lk("next"))
clr_btn = b3.button("清空", key=_lk("clr"))

if next_btn:
    st.session_state[_lk("offset")] = 0 if offset + batch_n >= total_n else offset + batch_n
    st.rerun()
if clr_btn:
    st.session_state.pop(_lk("df"), None)
    st.session_state[_lk("offset")] = 0
    st.rerun()

if run_btn:
    stages = {1} if target == "Stage 1" else ({2} if target == "Stage 2" else {1, 2})
    prog = st.progress(0.0)
    df_new = s1_screen_batch(sub_pool, workers, stages, bias_min, bias_max, lambda d, t: prog.progress(min(d / t, 1.0)))
    prog.empty()
    prev = st.session_state.get(_lk("df"))
    merged = pd.concat([prev, df_new], ignore_index=True).drop_duplicates(subset=["代號"], keep="last") if isinstance(prev, pd.DataFrame) and not prev.empty else df_new
    st.session_state[_lk("df")] = merged

merged = st.session_state.get(_lk("df"))
if isinstance(merged, pd.DataFrame) and not merged.empty:
    t1, t2 = st.tabs([f"Stage 1 ({(merged['階段'] == 'Stage 1').sum()})", f"Stage 2 ({(merged['階段'] == 'Stage 2').sum()})"])
    for tab, stg_name, tag in ((t1, "Stage 1", "s1"), (t2, "Stage 2", "s2")):
        with tab:
            sub_df = merged[merged["階段"] == stg_name].copy()
            if sub_df.empty:
                st.info(f"沒有 {stg_name}")
            else:
                st.dataframe(sub_df, use_container_width=True)
                opts = [f"{r['代號']} {r['名稱']}" for _, r in sub_df.iterrows()]
                pick = st.selectbox("看圖", opts, key=_lk(f"pick_{tag}"))
                code_pick = pick.split(" ")[0]
                sfx_pick = str(sub_df[sub_df["代號"] == code_pick]["來源"].iloc[0])
                ma_mode = st.selectbox("均線", ["全部 8 條", "65 / 260", "不顯示"], key=_lk(f"ma_{tag}"))
                render_stock_suite_lite(code_pick, sfx_pick, ma_mode, tag)



