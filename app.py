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

st.set_page_config(page_title="股票四階段｜線＋財＋數據", layout="wide")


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

# --- 參數設定 ---
CN = {
    "2049": "上銀",
    "2330": "台積電",
    "2454": "聯發科",
    "4919": "新唐",
    "6227": "茂綸",
    "6446": "藥華藥",
    "7765": "中華資安",
}
SCENES = {
    "4919": (131.0, 117.5, 87.0, "2024-06-01", 0.95),
    "6227": (135.0, 96.0, 74.0, "2023-12-01", 3.15),
}
MA_PERIODS = [13, 34, 55, 65, 144, 233, 260, 377]
MA_COLORS = {
    13: "#ef4444",   # 紅色
    34: "#f472b6",   # 粉紅色
    55: "#3b82f6",   # 藍色
    65: "#eab308",   # 黃色
    144: "#22c55e",  # 綠色
    233: "#fb923c",  # 橘色
    260: "#c2410c",  # 深橘色
    377: "#92400e",  # 咖啡色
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
    raw_code = c1.text_input("股票代號（例：4919、2330、2454、7765）", value="7765")
    custom_start = c2.text_input("起始日（留空則用預設／情境日）", value="")
    pos_x = c3.slider("均線展開寬度", min_value=0.95, max_value=3.20, value=2.40, step=0.05)
    submitted = c4.form_submit_button("開始分析")

# 一鍵切換均線組（放表單外，勾選立刻重畫）
t1, t2 = st.columns([1.4, 3.6])
show_all_ma = t1.checkbox("顯示全部 8 條均線（取消則只看 65 / 260）", value=True)
plot_ma_periods = MA_PERIODS if show_all_ma else [65, 260]
t2.caption(
    "目前均線：13 / 34 / 55 / 65 / 144 / 233 / 260 / 377"
    if show_all_ma
    else "目前均線：只顯示 65MA（黃）與 260MA（深橘）"
)

code = (
    raw_code.strip()
    .upper()
    .replace(".TW", "")
    .replace(".TWO", "")
    or "4919"
)

scene = SCENES.get(code)
start_dt = custom_start.strip() or (scene[3] if scene else "2023-12-01")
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
    yoy_v = eps_v = eps_g = pe_chg = None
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
                    f"{gm.iloc[-3]:.1f}→{gm.iloc[-2]:.1f}→{gm.iloc[-1]:.1f}% {arrow}"
                    if len(gm) >= 3
                    else f"{gm.iloc[-2]:.1f}→{gm.iloc[-1]:.1f}%"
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
        if len(pe_s) >= 7:
            pe_chg = pe_s.iloc[-1] / pe_s.iloc[-7] - 1

# --- 四階段判定 ---
p_chg = close.iloc[-1] / close.iloc[0] - 1
eps_up = eps_v is not None and eps_v > 0 and eps_g is not None and eps_g >= 0.15

if (
    (eps_v is not None and eps_v < 0)
    or ((yoy_v is not None and yoy_v >= 0.25) and (eps_g is None or eps_g < 0.15))
    or (p_chg >= 0.6 and not eps_up)
):
    stage, pos_h, pos_b, miss_h, miss_b, watch_h, watch_b = (
        1,
        "位置：初升段（估值先行）",
        "營收/題材先動，獲利未跟上。",
        "還缺：毛利率止跌",
        "確認回穩與存貨。",
        "看點：獲利兌現",
        f"追蹤 {yoy_txt}。",
    )
elif eps_up and (pe_chg is None or pe_chg >= -0.15):
    stage, pos_h, pos_b, miss_h, miss_b, watch_h, watch_b = (
        2,
        "位置：主升段（雙引擎）",
        "獲利與估值同步向上。",
        "還缺：高基期續航",
        "留意營收放緩。",
        "看點：毛利與籌碼",
        f"毛利率 {margin_txt}。",
    )
elif eps_up and pe_chg is not None and pe_chg < -0.15:
    stage, pos_h, pos_b, miss_h, miss_b, watch_h, watch_b = (
        3,
        "位置：末升段（估值壓縮）",
        "獲利高檔、本益比修正。",
        "還缺：新曲線",
        "提防利多出盡。",
        "看點：下檔支撐",
        f"本益比 {pe_txt}。",
    )
else:
    stage, pos_h, pos_b, miss_h, miss_b, watch_h, watch_b = (
        4,
        "位置：空頭／整理觀察",
        "供需再平衡，先看止跌。",
        "還缺：量縮打底",
        "等均線轉折。",
        "看點：風控優先",
        f"65MA {ma_now[65]:.1f}。",
    )

# --- 繪製儀表板 ---
bg = "#090f1d"
fig = plt.figure(figsize=(16.5, 13.5), facecolor=bg)

# 主標改為：股票代碼 + 名稱
header_main = f"{code} {name}" if name != code else code
fig.text(0.03, 0.94, header_main, color="white", fontsize=23, fontweight="bold", fontproperties=fp)
fig.text(
    0.265,
    0.942,
    f"（線＋財＋數據） [{src}]",
    color="#94a3b8",
    fontsize=13.5,
    fontproperties=fp,
)

legend_items = [
    (0.455, "13MA", MA_COLORS[13]),
    (0.502, "34MA", MA_COLORS[34]),
    (0.549, "55MA", MA_COLORS[55]),
    (0.596, "65MA", MA_COLORS[65]),
    (0.646, "144MA", MA_COLORS[144]),
    (0.702, "233MA", MA_COLORS[233]),
    (0.758, "260MA", MA_COLORS[260]),
    (0.814, "377MA", MA_COLORS[377]),
    (0.862, "股價", "#facc15"),
    (0.904, "EPS", "#60a5fa"),
    (0.968, "本益比", "#e879f9"),
]
for x_pos, label_txt, col in legend_items:
    alpha_l = 1.0 if (show_all_ma or label_txt in ("65MA", "260MA", "股價", "EPS", "本益比")) else 0.25
    fig.text(x_pos, 0.942, label_txt, color=col, alpha=alpha_l, fontsize=10.8, ha="right", fontproperties=fp)

ax = fig.add_axes([0.03, 0.33, 0.91, 0.57], facecolor=bg)
ax.set_xlim(0, 4)
ax.set_ylim(-0.02, 1.08)
ax.set_xticks(np.linspace(0.05, pos_x, 5))
ax.set_xticklabels(
    [d.strftime("%Y/%m") for d in pd.date_range(close.index[0], close.index[-1], periods=5)],
    color="#94a3b8",
    fontsize=9.5,
)
ax.set_yticks([0])
ax.set_yticklabels(["0"], color="#94a3b8", fontsize=10)
for sp in ["top", "right"]:
    ax.spines[sp].set_visible(False)
for sp in ["left", "bottom"]:
    ax.spines[sp].set_color("#475569")

stage_cols = [
    ("① 初升段", "需求來了，\n供給不足，\n本益比先拉", "#2dd4bf"),
    ("② 主升段", "供給小量增加，\nEPS開始增長，\n本益比往上推", "#fb7185"),
    ("③ 末升段", "供給大量出爐，\nEPS跳升，\n本益比下滑", "#60a5fa"),
    ("④ 空頭", "供需平衡，\n獲利下滑，\n本益比續跌", "#a78bfa"),
]
for i, (title, desc, col) in enumerate(stage_cols):
    ax.axvspan(i, i + 1, color=col, alpha=0.15 if i + 1 == stage else 0.08)
    if i:
        ax.axvline(i, color="#1e293b", lw=1.2)
    ax.text(i + 0.04, 0.99, title, color=col, fontsize=15.5, fontweight="bold", va="top", fontproperties=fp)
    ax.text(i + 0.04, 0.89, desc, color="#e2e8f0", fontsize=10.8, va="top", linespacing=1.35, fontproperties=fp)

c_vals = close.values.astype(float)
sm = pd.Series(c_vals).ffill().bfill().rolling(5, min_periods=1, center=True).mean().values
lo, hi = np.quantile(sm, 0.01), np.quantile(sm, 0.99)
span = hi - lo if hi != lo else 1.0
x_c = np.linspace(0.04, pos_x, len(c_vals))
y_c = 0.16 + 0.46 * np.clip((sm - lo) / span, 0, 1)

for p in plot_ma_periods:
    y_m = 0.16 + 0.46 * np.clip((ma_series[p].values.astype(float) - lo) / span, 0, 1)
    if not show_all_ma:
        lw, alpha = 1.6, 0.90
    else:
        lw = 1.6 if p in (13, 55, 65) else (1.3 if p in (34, 144, 233) else 1.0)
        alpha = 0.90 if p in (13, 55, 65, 144) else 0.55
    ax.plot(x_c, y_m, color=MA_COLORS[p], lw=lw, ls="-", alpha=alpha, zorder=4)

# 股價線只比均線略粗，避免蓋住均線
ax.plot(x_c, y_c, color="#facc15", lw=2.1, alpha=0.95, zorder=5)
hi_i = int(np.argmax(c_vals))
ax.scatter([x_c[hi_i]], [y_c[hi_i]], color="#fb7185", s=55, zorder=6)
ax.text(
    x_c[hi_i],
    min(0.73, y_c[hi_i] + 0.045),
    f"最高 {close.iloc[hi_i]:.1f} ▼",
    color="#fb7185",
    fontsize=9.8,
    ha="center",
    fontproperties=fp,
)

y_now = float(y_c[-1])
ax.axvline(pos_x, ymin=0.06, ymax=0.74, color="#cbd5e1", ls=":", lw=1.6)
ax.scatter([pos_x], [y_now], s=115, facecolor="#facc15", edgecolor="white", lw=2, zorder=7)
ax.text(
    pos_x,
    0.76,
    "現在位置",
    color="#090f1d",
    fontsize=10.5,
    fontweight="bold",
    ha="center",
    fontproperties=fp,
    bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="none"),
)
ax.text(
    pos_x - 0.04,
    y_now + 0.035,
    f"現在 {now_p:.1f}",
    color="white",
    fontsize=10.2,
    ha="right",
    fontproperties=fp,
)

x_all = np.linspace(0.05, 3.95, 220)
if len(eps_s) >= 2 and stage >= 3:
    rec = eps_s.tail(6).values
    ei = np.interp(np.linspace(0, 1, 220), np.linspace(0, 1, len(rec)), rec)
    en = np.full_like(ei, 0.5) if ei.max() == ei.min() else (ei - ei.min()) / (ei.max() - ei.min())
    y_eps = np.clip(
        0.16 + 0.30 * en + np.linspace(0, -0.16 if rec[-1] <= rec[-2] else 0.02, 220),
        0.12,
        0.58,
    )
else:
    y_eps = 0.16 + 0.48 * np.sin(np.clip((x_all - 0.35) / 3.55 * np.pi, 0, np.pi))

ax.plot(x_all, y_eps, color="#60a5fa", lw=2.2, ls="--", alpha=0.85, zorder=3)
ax.plot(
    x_all,
    0.14 + 0.34 * np.exp(-((x_all - 1.4) ** 2) / 1.8),
    color="#e879f9",
    lw=2.2,
    ls=":",
    alpha=0.85,
    zorder=3,
)

b_px, a_px, c_px = scene[:3] if scene else (now_p * 1.12, now_p, now_p * 0.74)
b_pct, c_pct = (b_px / now_p - 1) * 100, (c_px / now_p - 1) * 100
x_fut = np.linspace(pos_x, min(3.88, pos_x + 0.65), 50)
yb = float(np.clip(y_now + b_pct / 100 * 0.55, 0.48, 0.80))
ya = float(np.clip(y_now, 0.25, 0.68))
yc = float(np.clip(y_now + c_pct / 100 * 0.55, 0.12, 0.45))

for y_t, col, ls in [(yb, "#fb7185", "-"), (ya, "#e2e8f0", "--"), (yc, "#34d399", "-")]:
    ax.plot(x_fut, np.linspace(y_now, y_t, 50), color=col, lw=2.8, ls=ls, zorder=8)

tx = min(3.92, x_fut[-1] + 0.03)
ax.text(
    tx,
    yb,
    f"B {b_px:.0f} ▲{b_pct:.0f}%",
    color="white",
    fontsize=10,
    va="center",
    fontproperties=fp,
    bbox=dict(boxstyle="round,pad=0.22", facecolor="#881337", edgecolor="#fb7185"),
)
ax.text(
    tx,
    ya,
    f"A {a_px:.0f} 持平",
    color="#e2e8f0",
    fontsize=10,
    va="center",
    fontproperties=fp,
    bbox=dict(boxstyle="round,pad=0.2", facecolor="#1e293b", edgecolor="#94a3b8"),
)
ax.text(
    tx,
    yc,
    f"C {c_px:.0f} ▼{abs(c_pct):.0f}%",
    color="#6ee7b7",
    fontsize=10,
    va="center",
    fontproperties=fp,
    bbox=dict(boxstyle="round,pad=0.22", facecolor="#064e3b", edgecolor="#34d399"),
)

for x0, w, txt, bgc, txc in [
    (0.03, 0.445, "超額報酬", "#fb923c", "#1f130a"),
    (0.515, 0.425, "出貨量增", "#6366f1", "#eef2ff"),
]:
    bar = fig.add_axes([x0, 0.27, w, 0.032], facecolor=bgc)
    bar.set_xticks([])
    bar.set_yticks([])
    for sp in bar.spines.values():
        sp.set_visible(False)
    bar.text(0.5, 0.5, txt, color=txc, fontsize=11.5, fontweight="bold", ha="center", va="center", fontproperties=fp)

above = sum(1 for p in MA_PERIODS if now_p >= ma_now[p])
top_cards = [
    (f"{name} {code}", f"股價 {now_p:.1f} ({close.index[-1].strftime('%m/%d')})"),
    (yoy_txt, f"本益比 {pe_txt}"),
    (f"毛利率 {margin_txt}", f"13:{ma_now[13]:.1f} / 34:{ma_now[34]:.1f} / 55:{ma_now[55]:.1f} / 65:{ma_now[65]:.1f}"),
    (f"近四季 EPS {eps_txt}", f"144/233/260/377: {ma_now[144]:.1f}/{ma_now[233]:.1f}/{ma_now[260]:.1f}/{ma_now[377]:.1f} (站上{above}/8)"),
]
for i, (t1, t2) in enumerate(top_cards):
    box = fig.add_axes([0.03 + i * 0.235, 0.17, 0.225, 0.082], facecolor="#0f172a")
    box.set_xticks([])
    box.set_yticks([])
    for sp in box.spines.values():
        sp.set_color("#1e293b")
    box.text(0.05, 0.66, t1, color="white", fontsize=11.0, fontweight="bold", va="center", fontproperties=fp)
    box.text(0.05, 0.28, t2, color="#94a3b8", fontsize=8.8, va="center", fontproperties=fp)

for i, (head, body, col) in enumerate(
    [(pos_h, pos_b, "#2dd4bf"), (miss_h, miss_b, "#fb7185"), (watch_h, watch_b, "#facc15")]
):
    box = fig.add_axes([0.03 + i * 0.313, 0.03, 0.303, 0.12], facecolor="#0f172a")
    box.set_xticks([])
    box.set_yticks([])
    for sp in box.spines.values():
        sp.set_visible(False)
    box.axvline(0.015, color=col, lw=4)
    box.text(0.05, 0.72, head, color=col, fontsize=11.8, fontweight="bold", va="center", fontproperties=fp)
    box.text(0.05, 0.35, body, color="#cbd5e1", fontsize=9.8, va="center", fontproperties=fp)

st.pyplot(fig, clear_figure=True)

# --- 放大看目前階段圖 ---
stage_meta = {
    1: ("① 初升段", "#2dd4bf", "需求來了，供給不足，本益比先拉", pos_h, pos_b),
    2: ("② 主升段", "#fb7185", "供給小量增加，EPS開始增長，本益比往上推", pos_h, pos_b),
    3: ("③ 末升段", "#60a5fa", "供給大量出爐，EPS跳升，本益比下滑", pos_h, pos_b),
    4: ("④ 空頭", "#a78bfa", "供需平衡，獲利下滑，本益比續跌", pos_h, pos_b),
}
st_title, st_col, st_desc, st_h, st_b = stage_meta[stage]

with st.popover(f"🔍 放大看目前階段：{st_title}（站上 {above}/8）"):
    st.markdown(f"### {st_title} — {code} {name}")
    st.caption(f"{st_desc}｜最新收盤：{now_p:.2f}（{close.index[-1].strftime('%Y/%m/%d')}）")
    st.write(f"**{st_h}**：{st_b}")

    fig_z, ax_z = plt.subplots(figsize=(8.2, 5.4), facecolor=bg)
    ax_z.set_facecolor(bg)
    ax_z.axvspan(0, len(close) - 1, color=st_col, alpha=0.12)

    x_idx = np.arange(len(close))
    c_arr = close.values.astype(float)

    # 防呆：若情境價異常偏離現價超過 2 倍，改回現價比例
    b_show = b_px if (0 < b_px <= now_p * 2.0) else now_p * 1.12
    a_show = a_px if (0 < a_px <= now_p * 2.0) else now_p
    c_show = c_px if (c_px > 0 and c_px >= now_p * 0.3) else now_p * 0.85

    zoom_mas = MA_PERIODS if show_all_ma else [65, 260]
    y_min_candidates = [np.nanmin(c_arr), c_show]
    y_max_candidates = [np.nanmax(c_arr), b_show]

    for p in zoom_mas:
        m_arr = ma_series[p].values.astype(float)
        ax_z.plot(x_idx, m_arr, color=MA_COLORS[p], lw=1.15, alpha=0.85, label=f"{p}MA")
        y_min_candidates.append(np.nanmin(m_arr))
        y_max_candidates.append(np.nanmax(m_arr))

    ax_z.plot(x_idx, c_arr, color="#facc15", lw=2.2, alpha=0.98, zorder=5, label="股價")
    ax_z.scatter([len(close) - 1], [now_p], color="#facc15", edgecolor="white", s=65, zorder=6)

    y_lo = float(np.nanpercentile(y_min_candidates, 1))
    y_hi = float(np.nanpercentile(y_max_candidates, 99))
    pad = max((y_hi - y_lo) * 0.08, 1.0)
    ax_z.set_ylim(y_lo - pad, y_hi + pad)

    # 尾端只畫短短一段延伸線，不要折成尖角
    tail_x = [len(close) - 1, len(close) - 1 + max(3, int(len(close) * 0.06))]
    ax_z.plot(tail_x, [now_p, b_show], color="#fb7185", lw=1.8, ls="-")
    ax_z.plot(tail_x, [now_p, a_show], color="#e2e8f0", lw=1.4, ls="--")
    ax_z.plot(tail_x, [now_p, c_show], color="#34d399", lw=1.8, ls="-")

    ax_z.text(tail_x[-1], b_show, f" B {b_show:.0f}", color="#fb7185", fontsize=9, va="center", fontproperties=fp)
    ax_z.text(tail_x[-1], a_show, f" A {a_show:.0f}", color="#e2e8f0", fontsize=9, va="center", fontproperties=fp)
    ax_z.text(tail_x[-1], c_show, f" C {c_show:.0f}", color="#34d399", fontsize=9, va="center", fontproperties=fp)

    tick_pos = np.linspace(0, len(close) - 1, 4, dtype=int)
    ax_z.set_xticks(tick_pos)
    ax_z.set_xticklabels([close.index[i].strftime("%y/%m/%d") for i in tick_pos], color="#94a3b8", fontsize=8.5)
    ax_z.tick_params(axis="y", colors="#94a3b8", labelsize=8.5)
    ax_z.grid(True, alpha=0.18, color="#475569")
    leg = ax_z.legend(
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
        fontsize=7.8,
        facecolor="#0f172a",
        edgecolor="#334155",
    )
    for txt in leg.get_texts():
        txt.set_color("#e2e8f0")
        if fp is not None:
            txt.set_fontproperties(fp)
    fig_z.tight_layout()
    st.pyplot(fig_z, clear_figure=True)
