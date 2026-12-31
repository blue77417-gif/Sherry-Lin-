直接幫你把剛剛那份完整版再重整一次：補齊毛利／營益率／OCF 抓取、加上 3 / 5 / 8 / 13 MA 站上與跌破標記、修正 run_btn 觸發邏輯與 MA_COLORS／MA_STYLES／MA_WIDTHS 一致性，拿到就能直接跑。
import base64
import io
import json
import logging
import os
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import streamlit as st
import streamlit.components.v1 as components
import yfinance as yf
from matplotlib import font_manager as fm

logging.getLogger("yfinance").setLevel(logging.CRITICAL)
warnings.filterwarnings("ignore")

st.set_page_config(page_title="線＋財＋數據＋MA (14均線)", layout="wide")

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
        "C:/Windows/Fonts/msjh.ttc",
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

# 14 組均線設定：3紅、5粉紅、8螢光紫、13螢光粉、89深紫；55/144/233 虛線；65/260 加粗
MA_PERIODS = [3, 5, 8, 13, 21, 34, 55, 65, 89, 144, 233, 260, 377, 610]
MA_COLORS = {
    3: "#ef4444",    # 紅色
    5: "#f472b6",    # 粉紅色
    8: "#d946ef",    # 螢光紫
    13: "#ff4d94",   # 螢光粉
    21: "#facc15",   # 黃色
    34: "#d8b4fe",   # 淺紫色
    55: "#3b82f6",   # 藍色
    65: "#eab308",   # 金黃
    89: "#6b21a8",   # 深紫色
    144: "#22c55e",  # 綠色
    233: "#fb923c",  # 橘色
    260: "#c2410c",  # 深橘色
    377: "#ffffff",  # 白色
    610: "#64748b",  # 灰色
}
MA_STYLES = {55: "--", 144: "--", 233: "--"}
MA_WIDTHS = {3: 1.9, 5: 1.65, 8: 1.5, 13: 1.5, 65: 2.3, 260: 2.3}
FAST_MARK_PERIODS = (3, 5, 8, 13)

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

META_HINTS = {
    "6227": {
        "seg_note": "經營項目參考（2026 上半年）",
        "segments": [
            ("軟體服務 約 6%", "毛利高，剛起步"),
            ("記憶體 6→14%", "需求旺，占比翻倍"),
            ("AI伺服器系統 14→22%", "量暴增，毛利低"),
            ("其他 約 58%", "半導體元件，毛利約 9%"),
        ],
    },
    "2368": {
        "seg_note": "經營項目參考（2026 第三季）",
        "segments": [
            ("網通 15→17%", "占比回升"),
            ("AI伺服器 >50%", "規格升級"),
            ("一般伺服器 <27%", "主要靠量"),
            ("筆電 10→3%", "占比縮小"),
        ],
    },
    "7765": {
        "seg_note": "經營項目參考（2026 前三季）",
        "segments": [
            ("自有產品 1.7%", "年增 21%"),
            ("專業服務 47%", "年增 4%"),
            ("資安商品 26%", "年增 83%"),
            ("上網資安 26%", "年增 7%"),
        ],
    },
    "3008": {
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


def _detect_is_apple() -> bool:
    try:
        headers = getattr(st.context, "headers", None) or {}
        ua = str(headers.get("User-Agent", "") or headers.get("user-agent", "")).lower()
        return ("iphone" in ua) or ("ipad" in ua) or ("ipod" in ua)
    except Exception:
        return False


IS_APPLE_CLIENT = _detect_is_apple()


def _fig_to_png_bytes(fig_obj, dpi: int = 200) -> bytes:
    buf = io.BytesIO()
    fig_obj.savefig(
        buf,
        format="png",
        dpi=dpi,
        facecolor=fig_obj.get_facecolor(),
        bbox_inches="tight",
    )
    buf.seek(0)
    return buf.getvalue()


def render_pinchable_image(
    png_bytes: bytes,
    filename: str,
    label: str,
    slot_key: str,
    height: int = 560,
    max_h: str = "none",
):
    b64 = base64.b64encode(png_bytes).decode("utf-8")
    b64_json = json.dumps(b64)
    fn_safe = "".join(ch if ch.isalnum() else "_" for ch in slot_key)

    open_html = f"""
    <div style="margin-bottom:8px;">
      <button type="button" onclick="openPngTab_{fn_safe}()"
              style="width:100%;padding:12px 14px;background:#1e293b;color:#f8fafc;
                     border:1px solid #475569;border-radius:8px;font-size:15.5px;
                     font-weight:700;cursor:pointer;text-align:center;">
        ↗️ 新視窗開啟【{label}】原圖（可捏合放大，不重整主頁）
      </button>
    </div>
    <script>
      function openPngTab_{fn_safe}() {{
        const b64 = {b64_json};
        const bin = atob(b64);
        const len = bin.length;
        const arr = new Uint8Array(len);
        for (let i = 0; i < len; i++) arr[i] = bin.charCodeAt(i);
        const blob = new Blob([arr], {{ type: "image/png" }});
        const url = URL.createObjectURL(blob);
        const win = window.open(url, "_blank");
        if (!win) {{
          const a = document.createElement("a");
          a.href = url;
          a.target = "_blank";
          a.rel = "noopener";
          document.body.appendChild(a);
          a.click();
          a.remove();
        }}
        setTimeout(() => URL.revokeObjectURL(url), 60000);
      }}
    </script>
    """
    components.html(open_html, height=58)

    if IS_APPLE_CLIENT:
        st.image(
            png_bytes,
            caption=f"{filename}（iOS 若被擋彈窗，可點下方下載存檔後放大）",
            use_container_width=True,
        )
    else:
        data_uri = f"data:image/png;base64,{b64}"
        html = f"""
        <div style="width:100%;overflow:auto;-webkit-overflow-scrolling:touch;background:#070b14;border-radius:8px;padding:4px 0;">
          <img src="{data_uri}" alt="{filename}"
               style="width:100%;height:auto;max-height:{max_h};display:block;touch-action:pinch-zoom;" />
        </div>
        """
        components.html(html, height=height, scrolling=True)

    st.download_button(
        label=f"⬇️ 下載 {label}（備用）",
        data=png_bytes,
        file_name=filename,
        mime="image/png",
        use_container_width=True,
        key=f"dl_img_{slot_key}",
    )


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


@st.cache_data(ttl=86400, show_spinner=False)
def load_stock_name_map() -> dict:
    name_map = {}
    try:
        params = {"dataset": "TaiwanStockInfo"}
        if FINMIND_TOKEN:
            params["token"] = FINMIND_TOKEN
        resp = requests.get("https://api.finmindtrade.com/api/v4/data", params=params, timeout=15)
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
            info_dict = t.info or {}
            sname = (info_dict.get("shortName") or info_dict.get("longName") or "").strip()
            if sname:
                return f"{code}{sfx} · {sname}"
        except Exception:
            pass
    return f"{code}{suffix}" if suffix in (".TW", ".TWO") else code


def resolve_stock_name(code: str, suffix: str = "") -> tuple[str, str]:
    name_map = load_stock_name_map()
    zh_name = name_map.get(code) or CN.get(code, code)
    en_tag = fetch_yf_en_name(code, suffix)
    return zh_name, en_tag


@st.cache_data(ttl=600, show_spinner=False)
def load_price(code: str, fetch_dt: str):
    for suffix in [".TW", ".TWO"]:
        try:
            hist = yf.Ticker(code + suffix).history(start=fetch_dt, auto_adjust=True)["Close"].dropna()
            hist.index = to_naive(hist.index)
            hist = hist[~hist.index.duplicated(keep="last")].sort_index()
            if len(hist) >= 2:
                return hist, suffix
        except Exception:
            pass
    px = fm_get(code, "TaiwanStockPrice", fetch_dt)
    if not px.empty and {"date", "close"} <= set(px.columns):
        s = pd.Series(pd.to_numeric(px["close"], errors="coerce").values, index=to_naive(px["date"])).dropna()
        s = s[~s.index.duplicated(keep="last")].sort_index()
        if len(s) >= 2:
            return s, "FinMind"
    idx = pd.date_range(fetch_dt, periods=120, freq="B")
    return pd.Series(np.linspace(90, 130, len(idx)), index=idx), "備援線"


def _latest_type_value(df: pd.DataFrame, types: tuple[str, ...]) -> float | None:
    sub = df[df["type"].isin(types)].copy()
    if sub.empty:
        return None
    sub["date"] = to_naive(sub["date"])
    sub["value"] = pd.to_numeric(sub["value"], errors="coerce")
    sub = sub.dropna(subset=["value"]).sort_values("date")
    if sub.empty:
        return None
    return float(sub["value"].iloc[-1])


@st.cache_data(ttl=1800, show_spinner=False)
def load_fundamentals(code: str, start_dt: str) -> dict:
    out = {
        "yoy_txt": "營收YoY --",
        "pe_txt": "PE --",
        "margin_txt": "毛利/營益 --",
        "ocf_txt": "OCF --",
        "eps_txt": "EPS --",
        "yoy_v": None,
        "eps_v": None,
        "eps_g": None,
        "pe_v": None,
        "pe_chg": None,
    }
    rev = fm_get(code, "TaiwanStockMonthRevenue", start_dt)
    if not rev.empty and {"revenue", "date"} <= set(rev.columns):
        rev = rev.copy()
        rev["date"] = to_naive(rev["date"])
        rev["revenue"] = pd.to_numeric(rev["revenue"], errors="coerce")
        rev = rev.dropna(subset=["revenue"]).sort_values("date")
        if len(rev) >= 13:
            cur_r = float(rev["revenue"].iloc[-1])
            prev_r = float(rev["revenue"].iloc[-13])
            if prev_r > 0:
                yoy = cur_r / prev_r - 1
                out["yoy_v"] = yoy
                out["yoy_txt"] = f"營收YoY {yoy*100:+.1f}%"

    per = fm_get(code, "TaiwanStockPER", start_dt)
    if not per.empty and "PER" in per.columns:
        s_pe = pd.to_numeric(per["PER"], errors="coerce").dropna()
        if not s_pe.empty:
            pe_now = float(s_pe.iloc[-1])
            out["pe_v"] = pe_now
            out["pe_txt"] = f"PE {pe_now:.1f}x"
            if len(s_pe) >= 60 and float(s_pe.iloc[-60]) > 0:
                out["pe_chg"] = pe_now / float(s_pe.iloc[-60]) - 1

    fin = fm_get(code, "TaiwanStockFinancialStatements", start_dt)
    if not fin.empty and {"type", "value"} <= set(fin.columns):
        eps_s = fin[fin["type"].isin(["EPS", "BasicEarningsPerShare"])].copy()
        if not eps_s.empty:
            eps_s["date"] = to_naive(eps_s["date"])
            eps_s["value"] = pd.to_numeric(eps_s["value"], errors="coerce")
            eps_s = eps_s.dropna(subset=["value"]).sort_values("date")
            if not eps_s.empty:
                eps_now = float(eps_s["value"].iloc[-1])
                out["eps_v"] = eps_now
                out["eps_txt"] = f"EPS {eps_now:.2f}"
                if len(eps_s) >= 5 and float(eps_s["value"].iloc[-5]) != 0:
                    out["eps_g"] = eps_now / abs(float(eps_s["value"].iloc[-5])) - 1

        gp = _latest_type_value(fin, ("GrossProfit",))
        op = _latest_type_value(fin, ("OperatingIncome", "OperatingProfit"))
        rev_q = _latest_type_value(fin, ("Revenue", "SalesRevenue"))
        parts = []
        if gp is not None and rev_q and rev_q > 0:
            parts.append(f"毛利 {gp / rev_q * 100:.1f}%")
        if op is not None and rev_q and rev_q > 0:
            parts.append(f"營益 {op / rev_q * 100:.1f}%")
        if parts:
            out["margin_txt"] = " / ".join(parts)

    cf = fm_get(code, "TaiwanStockCashFlowsStatement", start_dt)
    if not cf.empty and {"type", "value"} <= set(cf.columns):
        ocf = _latest_type_value(
            cf,
            ("CashFlowsFromOperatingActivities", "OperatingCashFlow", "NetCashInflowFromOperatingActivities"),
        )
        if ocf is not None:
            out["ocf_txt"] = f"OCF {ocf / 1e8:+.1f}億" if abs(ocf) >= 1e7 else f"OCF {ocf:+.0f}"

    return out


def get_stage_sub(stage: int, bias65: float, above_cnt: int, now_p: float, ma260: float) -> str:
    if stage == 1:
        if bias65 < 0.05:
            return "一之一（剛突破）"
        if bias65 <= 0.12:
            return "一之二（趨勢成形）"
        return "一之三（短線過熱）"
    if stage == 2:
        return "二之一（多頭架構擴散）" if above_cnt < 11 else "二之二（全均線發散）"
    if stage == 3:
        return "三之一（高檔乖離過大）" if bias65 > 0.10 else "三之二（頭部背離確認）"
    return "四之一（有效破線）" if now_p < ma260 else "四之二（區間弱勢整理）"


def classify_stage(now_p, ma_now, above_cnt, yoy_v, eps_v, eps_g, pe_v, pe_chg, p_chg):
    ma65 = ma_now.get(65, 0.0)
    ma260 = ma_now.get(260, 0.0)
    bias65 = (now_p / ma65 - 1) if ma65 > 0 else 0.0
    ma_bull = (above_cnt >= 7) and (ma65 >= ma260)
    eps_up = (eps_v is not None) and (eps_v > 0) and (eps_g is not None) and (eps_g >= 0.15)
    rev_surge = (yoy_v is not None) and (yoy_v >= 0.25)

    if (eps_v is not None and eps_v < 0) or (not eps_up and (rev_surge or p_chg >= 0.45) and above_cnt >= 5):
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


def build_board_figure(
    code_s, header_s, en_tag_s, src_s, hint_d, close_s, ma_series_s, ma_now_s, above_cnt_s,
    now_p_s, as_of_s, yoy_txt_s, pe_txt_s, margin_txt_s, ocf_txt_s, eps_txt_s, eps_v_s, pe_v_s,
    stage_s, stage_label_s, stage_reason_s, pos_val, plot_ma, show_factors_val,
):
    bg = "#070b14"
    fig = plt.figure(figsize=(17.0, 12.4), facecolor=bg)
    fig.text(0.03, 0.946, header_s, color="#facc15", fontsize=31, fontweight="bold", fontproperties=fp)
    fig.text(0.03, 0.916, f"{en_tag_s}  ｜  （全14均線配置）", color="#cbd5e1", fontsize=15.5, fontproperties=fp)

    x_leg = 0.36
    for idx, p in enumerate(MA_PERIODS):
        row_y = 0.956 if idx < 7 else 0.934
        col_x = x_leg + (idx if idx < 7 else idx - 7) * 0.052
        is_above = now_p_s >= ma_now_s.get(p, now_p_s)
        mark = ("▲" if is_above else "▼") if p in FAST_MARK_PERIODS else ""
        fig.text(
            col_x,
            row_y,
            f"{p}MA{mark}",
            color=MA_COLORS[p],
            alpha=1.0 if p in plot_ma else 0.25,
            fontsize=10.5,
            fontweight="bold" if p in (3, 5, 8, 13, 65, 89, 260) else "normal",
            fontproperties=fp,
        )
    fig.text(0.965, 0.950, f"MA {above_cnt_s}/14 [{src_s}]", color="#94a3b8", fontsize=12.5, ha="right", fontproperties=fp)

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
        ax.axvspan(i, i + 1, color=col, alpha=0.22 if i + 1 == stage_s else 0.09)
        if i:
            ax.axvline(i, color="#1e293b", lw=1.2)
        ax.text(i + 0.03, 0.99, title, color="white", fontsize=19.5, fontweight="bold", va="top", fontproperties=fp)
        ax.text(i + 0.03, 0.87, desc, color="#e2e8f0", fontsize=13.5, va="top", linespacing=1.35, fontproperties=fp)

    stage_left, stage_right = float(stage_s - 1), float(stage_s)
    cur_x = stage_left + 0.14 + 0.56 * float(np.clip((pos_val - 0.95) / (3.20 - 0.95), 0.0, 1.0))
    c_vals = close_s.values.astype(float)
    sm = pd.Series(c_vals).ffill().bfill().rolling(5, min_periods=1, center=True).mean().values
    lo, hi = np.quantile(sm, 0.01), np.quantile(sm, 0.99)
    span = hi - lo if hi != lo else 1.0
    x_c = np.linspace(max(0.03, stage_left - 0.85), cur_x, len(c_vals))
    y_c = 0.25 + 0.42 * np.clip((sm - lo) / span, 0, 1)

    for p in MA_PERIODS:
        if p not in plot_ma:
            continue
        y_m = 0.25 + 0.42 * np.clip((ma_series_s[p].values.astype(float) - lo) / span, 0, 1)
        lw = MA_WIDTHS.get(p, 1.2)
        ls = MA_STYLES.get(p, "-")
        alpha = 0.95 if p in (3, 5, 8, 13, 65, 89, 260) else 0.80
        ax.plot(x_c, y_m, color=MA_COLORS[p], lw=lw, ls=ls, alpha=alpha, zorder=3)
        if p in FAST_MARK_PERIODS:
            above_now = float(c_vals[-1]) >= float(ma_series_s[p].iloc[-1])
            ax.scatter(
                [x_c[-1]],
                [y_m[-1]],
                marker="^" if above_now else "v",
                s=52,
                color=MA_COLORS[p],
                edgecolor="#070b14",
                lw=0.7,
                zorder=6,
            )
    ax.plot(x_c, y_c, color="#facc15", lw=2.5, zorder=5)

    eps_y, pe_y = 0.085, 0.160
    if show_factors_val:
        t_lin = np.linspace(0, 1, len(c_vals))
        eps_curve = 0.075 + 0.045 * np.sin(t_lin * np.pi * 0.9) + 0.015 * t_lin
        pe_curve = 0.155 + 0.045 * np.sin(t_lin * np.pi * 1.1) + 0.015 * (1 - t_lin)
        ax.plot(x_c, eps_curve, color="#e879f9", lw=1.7, ls="-.", alpha=0.90, zorder=4)
        ax.plot(x_c, pe_curve, color="#38bdf8", lw=1.8, ls=":", alpha=0.92, zorder=4)
        eps_y, pe_y = float(eps_curve[-1]), float(pe_curve[-1])

    hi_i = int(np.argmax(sm))
    ax.scatter([x_c[hi_i]], [y_c[hi_i]], color="#f43f5e", s=55, zorder=6)
    ax.text(x_c[hi_i], min(0.76, y_c[hi_i] + 0.08), f"最高 {sm[hi_i]:.1f}\n▼", color="#fb7185", fontsize=12, fontweight="bold", ha="center", fontproperties=fp)

    y_now = float(y_c[-1])
    ax.axvline(cur_x, ymin=0.05, ymax=0.75, color="#e2e8f0", ls=":", lw=1.6)
    ax.scatter([cur_x], [y_now], s=120, facecolor="#facc15", edgecolor="white", lw=2, zorder=7)
    ax.text(cur_x, 0.77, "現在位置", color="#070b14", fontsize=12.5, fontweight="bold", ha="center", fontproperties=fp, bbox=dict(boxstyle="square,pad=0.24", facecolor="white", edgecolor="none"))
    ax.text(cur_x - 0.02, y_now + 0.04, f"現在 {now_p_s:.0f}", color="white", fontsize=13, fontweight="bold", ha="right", fontproperties=fp)

    if eps_v_s is not None:
        ax.scatter([cur_x], [eps_y], color="#e879f9", s=55, zorder=6)
        ax.text(cur_x + 0.02, eps_y, f"EPS {eps_v_s:.1f} 元（粉線）", color="#f0abfc", fontsize=11.5, fontweight="bold", va="center", fontproperties=fp)
    if pe_v_s is not None:
        ax.scatter([cur_x], [pe_y], color="#38bdf8", s=55, zorder=6)
        ax.text(cur_x + 0.02, pe_y, f"PE {pe_v_s:.1f} 倍（藍線）", color="#7dd3fc", fontsize=11.5, fontweight="bold", va="center", fontproperties=fp)

    b_px = max(now_p_s * 1.15, ma_now_s.get(65, now_p_s) * 1.35)
    a_px = now_p_s
    c_px = min(now_p_s * 0.88, max(ma_now_s.get(65, now_p_s), now_p_s * 0.80))
    if c_px >= a_px:
        c_px = a_px * 0.90
    b_pct = (b_px / now_p_s - 1) * 100
    c_pct = (c_px / now_p_s - 1) * 100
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
        ax.text(tx, y_t, txt, color=fg_c, fontsize=11.5, fontweight="bold", ha="left", va="center", fontproperties=fp, bbox=dict(boxstyle="round,pad=0.22", facecolor=bg_c, edgecolor="none"))

    ax.set_xticks([0.05, 1.05, 2.05, 3.05])
    ax.set_xticklabels([close_s.index[0].strftime("%Y/%m"), "", "", close_s.index[-1].strftime("%Y/%m")], color="#94a3b8", fontsize=11.5)

    for b_ax, txt in [
        (fig.add_axes([0.23, 0.370, 0.24, 0.034], facecolor="#e11d48"), "超額報酬"),
        (fig.add_axes([0.54, 0.370, 0.24, 0.034], facecolor="#6366f1"), "出貨量增"),
    ]:
        b_ax.set_xticks([])
        b_ax.set_yticks([])
        for sp in b_ax.spines.values():
            sp.set_visible(False)
        b_ax.text(0.5, 0.5, txt, color="white", fontsize=14, fontweight="bold", ha="center", va="center", fontproperties=fp)
    fig.text(0.51, 0.346, hint_d.get("seg_note", "經營項目各在哪一段（依代號補充）"), color="#94a3b8", fontsize=11.5, ha="center", fontproperties=fp)

    segs = hint_d.get(
        "segments",
        [("主力業務 1", "待填入營收占比"), ("主力業務 2", "待填入營收占比"), ("主力業務 3", "待填入營收占比"), ("其他業務", "待填入營收占比")],
    )
    for i, (s_title, s_sub) in enumerate(segs[:4]):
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
    sum_box.text(0.015, 0.68, header_s, color="white", fontsize=14.5, fontweight="bold", va="center", fontproperties=fp)
    sum_box.text(0.015, 0.28, f"股價 {now_p_s:.0f} 元 ({as_of_s})｜MA {above_cnt_s}/14", color="#94a3b8", fontsize=11.5, va="center", fontproperties=fp)
    sum_box.text(0.24, 0.68, yoy_txt_s, color="#e2e8f0", fontsize=13, fontweight="bold", va="center", fontproperties=fp)
    sum_box.text(0.24, 0.28, pe_txt_s, color="#7dd3fc", fontsize=12, va="center", fontproperties=fp)
    sum_box.text(0.43, 0.68, margin_txt_s, color="#e2e8f0", fontsize=13, fontweight="bold", va="center", fontproperties=fp)
    sum_box.text(0.43, 0.28, ocf_txt_s, color="#cbd5e1", fontsize=12, va="center", fontproperties=fp)
    sum_box.text(0.70, 0.68, eps_txt_s, color="#f0abfc", fontsize=13, fontweight="bold", va="center", fontproperties=fp)
    sum_box.text(0.70, 0.28, f"65MA {ma_now_s.get(65,0):.1f} / 260MA {ma_now_s.get(260,0):.1f}", color="#94a3b8", fontsize=11.5, va="center", fontproperties=fp)

    bias65_pct = (now_p_s / ma_now_s.get(65, 1) - 1) * 100 if ma_now_s.get(65, 0) > 0 else 0.0
    thesis = (
        (f"位置：{stage_label_s}", stage_reason_s),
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

    png_bytes = _fig_to_png_bytes(fig, dpi=220)
    plt.close(fig)
    return png_bytes


def build_zoom_figure(close_s, ma_series_s, now_p_s, plot_ma):
    bg = "#070b14"
    fig_z = plt.figure(figsize=(17.0, 12.0), facecolor=bg)
    gs = fig_z.add_gridspec(2, 1, height_ratios=[2.20, 1.35], hspace=0.30)
    ax_z = fig_z.add_subplot(gs[0])
    ax_z.set_facecolor(bg)

    x_idx = np.arange(len(close_s))
    active_periods = [p for p in MA_PERIODS if p in (plot_ma or [])]
    for p in active_periods:
        lw = MA_WIDTHS.get(p, 1.35)
        ls = MA_STYLES.get(p, "-")
        s_vals = ma_series_s[p].values.astype(float)
        above_now = float(close_s.iloc[-1]) >= float(s_vals[-1])
        mark = ("▲" if above_now else "▼") if p in FAST_MARK_PERIODS else ""
        ax_z.plot(x_idx, s_vals, color=MA_COLORS[p], lw=lw, ls=ls, alpha=0.92, label=f"{p}MA{mark}")
        if p in FAST_MARK_PERIODS:
            ax_z.scatter(
                [x_idx[-1]],
                [s_vals[-1]],
                marker="^" if above_now else "v",
                s=65,
                color=MA_COLORS[p],
                edgecolor="#070b14",
                lw=0.7,
                zorder=6,
            )
    ax_z.plot(x_idx, close_s.values.astype(float), color="#facc15", lw=2.5, zorder=5, label="股價")
    ax_z.scatter([len(close_s) - 1], [now_p_s], color="#facc15", edgecolor="white", s=95, zorder=6)

    tick_pos = np.linspace(0, len(close_s) - 1, 6, dtype=int)
    ax_z.set_xticks(tick_pos)
    ax_z.set_xticklabels([close_s.index[i].strftime("%y/%m/%d") for i in tick_pos], color="#94a3b8", fontsize=11.5)
    ax_z.tick_params(axis="y", colors="#94a3b8", labelsize=11.5)
    ax_z.grid(True, alpha=0.18, color="#475569")
    for sp in ["top", "right"]:
        ax_z.spines[sp].set_visible(False)
    for sp in ["left", "bottom"]:
        ax_z.spines[sp].set_color("#334155")

    leg = ax_z.legend(
        loc="upper left",
        bbox_to_anchor=(1.01, 1.0),
        fontsize=10.5,
        facecolor="#0f172a",
        edgecolor="#334155",
    )
    for txt in leg.get_texts():
        txt.set_color("#e2e8f0")
        if fp is not None:
            txt.set_fontproperties(fp)

    ax_t = fig_z.add_subplot(gs[1])
    ax_t.set_facecolor(bg)
    ax_t.axis("off")

    headers = ["均線", "狀態", "數值", "上下", "乖離%"]
    table_rows, cell_colors, row_periods = [], [], []
    for p in MA_PERIODS:
        row_periods.append(p)
        s_ma = ma_series_s[p].dropna()
        if s_ma.empty:
            table_rows.append([f"{p}MA", "--", "--", "--", "--"])
            cell_colors.append(["#0f172a"] * 5)
            continue
        cur_v = float(s_ma.iloc[-1])
        prev_v = float(s_ma.iloc[-2]) if len(s_ma) >= 2 else cur_v
        up_dn = "↑ 往上" if cur_v > prev_v else ("↓ 往下" if cur_v < prev_v else "→ 持平")
        above = now_p_s >= cur_v
        status = ("▲ 站上" if above else "▼ 跌破") if p in FAST_MARK_PERIODS else ("站上" if above else "跌破")
        bias_pct = ((now_p_s / cur_v - 1) * 100) if cur_v > 0 else 0.0
        table_rows.append([f"{p}MA", status, f"{cur_v:.2f}", up_dn, f"{bias_pct:+.1f}%"])
        row_bg = "#111c2e" if above else "#1e131b"
        cell_colors.append(["#0f172a", row_bg, "#0f172a", row_bg, row_bg])

    tbl = ax_t.table(
        cellText=table_rows,
        colLabels=headers,
        cellColours=cell_colors,
        colColours=["#1e293b"] * 5,
        cellLoc="center",
        loc="center",
        bbox=[0.0, 0.0, 1.0, 1.0],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10.5)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#334155")
        txt = cell.get_text()
        if fp is not None:
            txt.set_fontproperties(fp)
        if r == 0:
            txt.set_color("#f8fafc")
            txt.set_weight("bold")
        elif c == 0 and 1 <= r <= len(row_periods):
            txt.set_color(MA_COLORS.get(row_periods[r - 1], "#e2e8f0"))
            txt.set_weight("bold")
        else:
            txt.set_color("#e2e8f0")

    png_bytes = _fig_to_png_bytes(fig_z, dpi=220)
    plt.close(fig_z)
    return png_bytes


def render_tv_widget(code: str, suffix: str):
    ex = "TPEX" if suffix == ".TWO" else "TWSE"
    sym = f"{ex}:{code}"
    html = f"""
    <div class="tradingview-widget-container" style="height:520px;width:100%;">
      <div id="tv_{code}" style="height:100%;width:100%;"></div>
      <script type="text/javascript" src="https://s3.tradingview.com/tv.js"></script>
      <script type="text/javascript">
        new TradingView.widget({{
          "autosize": true,
          "symbol": "{sym}",
          "interval": "D",
          "timezone": "Asia/Taipei",
          "theme": "dark",
          "style": "1",
          "locale": "zh_TW",
          "enable_publishing": false,
          "hide_side_toolbar": false,
          "allow_symbol_change": true,
          "container_id": "tv_{code}"
        }});
      </script>
    </div>
    """
    components.html(html, height=530)


with st.sidebar:
    st.header("參數設定")
    codes_raw = st.text_input("股票代號（逗號分隔）", value="2330, 2368, 3008, 6227")
    lookback_days = st.slider("K線回看天數", min_value=240, max_value=1600, value=900, step=60)
    plot_ma = st.multiselect("顯示均線（14組）", options=MA_PERIODS, default=MA_PERIODS)
    show_factors = st.checkbox("顯示 EPS/PE 示意曲線", value=True)
    show_tv = st.checkbox("顯示 TradingView 嵌入", value=False)
    run_btn = st.button("更新看板", type="primary", use_container_width=True)

if "dashboard_params" not in st.session_state or run_btn:
    st.session_state["dashboard_params"] = {
        "codes_raw": codes_raw,
        "lookback_days": lookback_days,
        "plot_ma": list(plot_ma),
        "show_factors": show_factors,
        "show_tv": show_tv,
    }

active_cfg = st.session_state["dashboard_params"]
codes = [c.strip().upper() for c in active_cfg["codes_raw"].split(",") if c.strip()]
if not codes:
    st.warning("請輸入至少一個股票代號。")
    st.stop()

fetch_dt = (pd.Timestamp.now(tz="Asia/Taipei") - pd.Timedelta(days=active_cfg["lookback_days"] + 420)).strftime("%Y-%m-%d")
fund_start_dt = (pd.Timestamp.now(tz="Asia/Taipei") - pd.Timedelta(days=900)).strftime("%Y-%m-%d")


def _process_one(code: str):
    close_s, src_s = load_price(code, fetch_dt)
    zh_name, en_tag = resolve_stock_name(code, src_s)
    ma_series = {p: close_s.rolling(p, min_periods=1).mean() for p in MA_PERIODS}
    now_p = float(close_s.iloc[-1])
    ma_now = {p: float(ma_series[p].iloc[-1]) for p in MA_PERIODS}
    above_cnt = sum(1 for p in MA_PERIODS if now_p >= ma_now[p])
    p_chg = float(close_s.iloc[-1] / close_s.iloc[0] - 1) if len(close_s) >= 2 and close_s.iloc[0] > 0 else 0.0

    fund = load_fundamentals(code, fund_start_dt)
    stage, stage_label, stage_reason = classify_stage(
        now_p, ma_now, above_cnt,
        fund["yoy_v"], fund["eps_v"], fund["eps_g"], fund["pe_v"], fund["pe_chg"], p_chg,
    )
    pos_val = (stage - 0.45) + float(np.clip((now_p / max(ma_now.get(65, now_p), 1e-6) - 0.85) * 2.5, 0.0, 0.8))
    header = f"{code} {zh_name}"
    as_of = close_s.index[-1].strftime("%Y-%m-%d")
    hint_d = META_HINTS.get(code, {})

    plot_set = set(active_cfg["plot_ma"])
    board_png = build_board_figure(
        code, header, en_tag, src_s, hint_d, close_s, ma_series, ma_now, above_cnt,
        now_p, as_of, fund["yoy_txt"], fund["pe_txt"], fund["margin_txt"], fund["ocf_txt"],
        fund["eps_txt"], fund["eps_v"], fund["pe_v"], stage, stage_label, stage_reason,
        pos_val, plot_set, active_cfg["show_factors"],
    )
    zoom_png = build_zoom_figure(close_s, ma_series, now_p, plot_set)
    return {
        "code": code,
        "header": header,
        "src": src_s,
        "now_p": now_p,
        "above_cnt": above_cnt,
        "stage_label": stage_label,
        "fund": fund,
        "board_png": board_png,
        "zoom_png": zoom_png,
    }


with st.spinner("抓取行情與繪製 14 均線看板..."):
    results = []
    with ThreadPoolExecutor(max_workers=min(6, len(codes))) as ex:
        futs = {ex.submit(_process_one, c): c for c in codes}
        for fut in as_completed(futs):
            results.append(fut.result())
    order_map = {c: i for i, c in enumerate(codes)}
    results.sort(key=lambda x: order_map.get(x["code"], 999))

tabs = st.tabs([r["header"] for r in results])
for tab, r in zip(tabs, results):
    with tab:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("最新收盤", f"{r['now_p']:.2f}")
        c2.metric("站上均線", f"{r['above_cnt']} / 14")
        c3.metric("階段判讀", r["stage_label"])
        c4.metric("毛利 / 營益", r["fund"]["margin_txt"])

        st.caption(f"{r['fund']['yoy_txt']} ｜ {r['fund']['pe_txt']} ｜ {r['fund']['eps_txt']} ｜ {r['fund']['ocf_txt']}")

        sub_t1, sub_t2 = st.tabs(["主圖看板", "放大＋14均線明細"])
        with sub_t1:
            render_pinchable_image(
                r["board_png"],
                filename=f"{r['code']}_board_14ma.png",
                label=f"{r['header']} 主圖",
                slot_key=f"board_{r['code']}",
                height=680,
            )
        with sub_t2:
            render_pinchable_image(
                r["zoom_png"],
                filename=f"{r['code']}_zoom_14ma.png",
                label=f"{r['header']} 放大圖",
                slot_key=f"zoom_{r['code']}",
                height=680,
            )

        if active_cfg["show_tv"]:
            render_tv_widget(r["code"], r["src"])

