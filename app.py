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

MA_PERIODS = [3, 5, 8, 13, 21, 34, 55, 65, 89, 144, 233, 260, 377, 610]
MA_DASHED = {55, 144, 233}
PRICE_LW = 1.25
MA_COLORS = {
    3: "#ff0000",
    5: "#ffb3a7",
    8: "#06b6d4",
    13: "#ff1493",
    21: "#ffd700",
    34: "#c084fc",
    55: "#3b82f6",
    65: "#eab308",
    89: "#6b21a8",
    144: "#22c55e",
    233: "#fb923c",
    260: "#ea580c",
    377: "#ffffff",
    610: "#94a3b8",
}
MA_WIDTHS = {
    p: (PRICE_LW if p in (65, 260) else (1.9 if p in MA_DASHED else 1.25))
    for p in MA_PERIODS
}
MA_STYLES = {p: ("--" if p in MA_DASHED else "-") for p in MA_PERIODS}
MA_COUNT = len(MA_PERIODS)


def get_confirmed_ma_periods(scope: str = "global") -> list[int]:
    key = f"ma_confirmed_{scope}"
    st.session_state.setdefault(key, list(MA_PERIODS))
    allowed = set(MA_PERIODS)
    return [p for p in st.session_state[key] if p in allowed]


def render_ma_sync_panel(
    scope: str = "global",
    code: str = "",
    ma_series: dict | None = None,
    now_p: float | None = None,
) -> list[int]:
    conf_key = f"ma_confirmed_{scope}"
    draft_key = f"ma_draft_{scope}"
    st.session_state.setdefault(conf_key, list(MA_PERIODS))
    st.session_state.setdefault(draft_key, list(st.session_state[conf_key]))

    draft_set = {p for p in st.session_state[draft_key] if p in MA_PERIODS}
    prefix = f"ma_chk_{scope}_{code}"

    for row_periods in (MA_PERIODS[:7], MA_PERIODS[7:]):
        cols = st.columns(7)
        for col, p in zip(cols, row_periods):
            label = f"{p}MA"
            if ma_series and p in ma_series and now_p is not None:
                s_ma = ma_series[p].dropna()
                if not s_ma.empty:
                    cur_v = float(s_ma.iloc[-1])
                    prev_v = float(s_ma.iloc[-2]) if len(s_ma) >= 2 else cur_v
                    arrow = "↑" if cur_v > prev_v else ("↓" if cur_v < prev_v else "→")
                    bias = ((now_p / cur_v - 1.0) * 100.0) if cur_v > 0 else 0.0
                    label = f"{p}{arrow} {bias:+.1f}%"
            chk_key = f"{prefix}_{p}"
            if chk_key not in st.session_state:
                st.session_state[chk_key] = p in draft_set
            checked = col.checkbox(label, key=chk_key)
            if checked:
                draft_set.add(p)
            else:
                draft_set.discard(p)

    st.session_state[draft_key] = [p for p in MA_PERIODS if p in draft_set]

    c_ok, c_all, c_none, c_reset, c_info = st.columns([1.5, 0.75, 0.75, 1.0, 3.0])
    if c_ok.button("確認出圖", type="primary", use_container_width=True, key=f"ma_ok_{scope}_{code}"):
        st.session_state[conf_key] = list(st.session_state[draft_key])
        st.rerun()
    if c_all.button("全選", use_container_width=True, key=f"ma_all_{scope}_{code}"):
        st.session_state[draft_key] = list(MA_PERIODS)
        for p in MA_PERIODS:
            st.session_state[f"{prefix}_{p}"] = True
        st.rerun()
    if c_none.button("全消", use_container_width=True, key=f"ma_none_{scope}_{code}"):
        st.session_state[draft_key] = []
        for p in MA_PERIODS:
            st.session_state[f"{prefix}_{p}"] = False
        st.rerun()
    if c_reset.button("還原預設", use_container_width=True, key=f"ma_reset_{scope}_{code}"):
        default_ma = list(MA_PERIODS)
        st.session_state[draft_key] = default_ma
        st.session_state[conf_key] = list(default_ma)
        for p in MA_PERIODS:
            st.session_state[f"{prefix}_{p}"] = True
        st.rerun()

    confirmed = get_confirmed_ma_periods(scope)
    c_info.caption("已確認：" + (", ".join(f"{p}MA" for p in confirmed) if confirmed else "無（僅K線）"))
    return confirmed


def build_tradingview_url(code_s: str, suffix: str = "") -> str:
    clean = str(code_s).strip().upper().replace(".TW", "").replace(".TWO", "")
    exchange = "TPEX" if suffix == ".TWO" else "TWSE"
    return f"https://tw.tradingview.com/chart/?symbol={exchange}%3A{clean}"


def format_ma_inline_label(period: int, ma_val: float, prev_ma_val: float, now_p: float) -> str:
    light = "🟢" if now_p >= ma_val else "⚪"
    if ma_val > prev_ma_val:
        arrow = "↑"
    elif ma_val < prev_ma_val:
        arrow = "↓"
    else:
        arrow = "→"
    bias_pct = ((now_p / ma_val - 1.0) * 100.0) if ma_val > 0 else 0.0
    return f"{light} {period} {arrow} : {ma_val:.2f} ({bias_pct:+.1f}%)"


def build_four_layer_row_info(
    stage_v: int,
    sub_code: str,
    label_v: str,
    above_v: int,
    bias_pct: float,
    now_p_v: float,
    ma65_v: float,
    ma260_v: float,
    eps_v,
) -> dict:
    chart_txt = f"S{stage_v}({sub_code})·{label_v}"

    if now_p_v < ma65_v and now_p_v < ma260_v:
        ma_pos = "65/260雙壓"
    elif now_p_v >= ma65_v and now_p_v >= ma260_v:
        ma_pos = "站穩65/260"
    elif now_p_v >= ma260_v:
        ma_pos = "站年線待65MA"
    else:
        ma_pos = "站65MA壓260"
    ma_txt = f"{above_v}/{MA_COUNT}｜乖離{bias_pct:+.1f}%｜{ma_pos}"

    if stage_v == 1 and eps_v is not None and eps_v < 0 and above_v < 6:
        note_txt = "⚠️ 虧損破線偏整理"
        short_txt = f"偽S1：EPS<0僅{above_v}/{MA_COUNT}，先別當起漲"
    elif stage_v == 1 and eps_v is not None and eps_v < 0 and above_v >= 6:
        note_txt = "留意乖離與財報"
        short_txt = f"像S1：急拉{above_v}/{MA_COUNT}，但基本面未跟上"
    elif above_v >= 9:
        note_txt = "偏強看量能與壓力"
        short_txt = f"多頭結構：站上{above_v}/{MA_COUNT}，控管追高"
    elif above_v <= 4:
        note_txt = "⚠️ 弱勢先看止跌"
        short_txt = f"偏弱整理：僅{above_v}/{MA_COUNT}，等量縮打底"
    else:
        note_txt = "確認期重風控"
        short_txt = f"中性觀察：{above_v}/{MA_COUNT}，看支撐攻防"

    return {
        "簡單說": short_txt,
        "圖面判定": chart_txt,
        "均線結構": ma_txt,
        "結論提醒": note_txt,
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
    ma65 = ma_now.get(65, 0.0)
    ma260 = ma_now.get(260, 0.0)
    bias65 = (now_p / ma65 - 1) if ma65 > 0 else 0.0
    ma_bull = (above_cnt >= 9) and (ma65 >= ma260)
    eps_up = (eps_v is not None) and (eps_v > 0) and (eps_g is not None) and (eps_g >= 0.15)
    rev_surge = (yoy_v is not None) and (yoy_v >= 0.25)

    if (eps_v is not None and eps_v < 0) or (not eps_up and (rev_surge or p_chg >= 0.45) and above_cnt >= 6):
        stage, base_label, reason = 1, "初升段（題材/估值先行）", "營收或價格先動，獲利尚未全面兌現。"
    elif eps_up and (pe_chg is None or pe_chg >= -0.15):
        stage, base_label, reason = 2, "主升段（雙引擎）", "獲利動能與估值同步向上。"
    elif ma_bull and (rev_surge or (eps_v is not None and eps_v > 0)):
        stage, base_label, reason = 2, "主升段（均線/營收共振）", "站穩多數均線且基本面維持擴張。"
    elif eps_up and pe_chg is not None and pe_chg < -0.15:
        stage, base_label, reason = 3, "末升段（估值壓縮）", "獲利仍在高檔，但本益比開始修正。"
    elif above_cnt <= 4 or (now_p < ma260 and bias65 < -0.05):
        stage, base_label, reason = 4, "空頭／整理觀察", "均線結構偏弱，先看止跌與量縮打底。"
    else:
        stage = 1 if bias65 >= 0.15 else 4
        base_label = "待核對（財報缺漏防呆）"
        reason = "部分季報/PE 缺漏，避免直接塞入空頭。"

    if eps_v is not None and eps_v < 0:
        if above_cnt < 6:
            reason += f"｜⚠️ 線型不像 S1（僅站上 {above_cnt}/{MA_COUNT}，偏向高檔回落/整理）"
        else:
            reason += f"｜線型像 S1（已站上 {above_cnt}/{MA_COUNT}，留意乖離與基本面）"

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
    fig.text(0.03, 0.916, f"{en_tag_s}  ｜  （線+財+數據）", color="#cbd5e1", fontsize=15.5, fontproperties=fp)

    x_leg = 0.42
    for p in MA_PERIODS[:7]:
        fig.text(
            x_leg, 0.952, f"{p}MA", color=MA_COLORS[p],
            alpha=1.0 if p in plot_ma else 0.25, fontsize=10.5,
            fontweight="bold" if p in (65, 260) else "normal", fontproperties=fp,
        )
        x_leg += 0.042
    fig.text(0.965, 0.950, f"MA {above_cnt_s}/{MA_COUNT} [{src_s}]", color="#94a3b8", fontsize=12.5, ha="right", fontproperties=fp)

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

    for p in plot_ma:
        y_m = 0.25 + 0.42 * np.clip((ma_series_s[p].values.astype(float) - lo) / span, 0, 1)
        ax.plot(
            x_c, y_m, color=MA_COLORS[p],
            lw=MA_WIDTHS.get(p, 1.25), linestyle=MA_STYLES.get(p, "-"),
            alpha=0.88, zorder=3,
        )
    ax.plot(x_c, y_c, color="#facc15", lw=PRICE_LW, zorder=5)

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
    sum_box.text(0.015, 0.28, f"股價 {now_p_s:.0f} 元 ({as_of_s})｜MA {above_cnt_s}/{MA_COUNT}", color="#94a3b8", fontsize=11.5, va="center", fontproperties=fp)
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


def build_zoom_figure(close_s, ma_series_s, now_p_s, plot_ma, code_s: str = "", suffix: str = ""):
    bg = "#070b14"
    fig_z = plt.figure(figsize=(18.2, 11.2), facecolor=bg)
    gs = fig_z.add_gridspec(2, 1, height_ratios=[3.35, 0.95], hspace=0.18)
    ax_z = fig_z.add_subplot(gs[0])
    ax_z.set_facecolor(bg)

    x_idx = np.arange(len(close_s))
    active_periods = [p for p in plot_ma if p in MA_PERIODS] if plot_ma is not None else MA_PERIODS

    label_items = []
    for p in active_periods:
        s_ma = ma_series_s[p].dropna()
        if s_ma.empty:
            continue
        cur_v = float(s_ma.iloc[-1])
        prev_v = float(s_ma.iloc[-2]) if len(s_ma) >= 2 else cur_v
        label_items.append((p, cur_v, format_ma_inline_label(p, cur_v, prev_v, now_p_s)))

    for p in active_periods:
        vals = ma_series_s[p].values.astype(float)
        ax_z.plot(
            x_idx, vals, color=MA_COLORS[p],
            lw=MA_WIDTHS.get(p, 1.35), linestyle=MA_STYLES.get(p, "-"),
            alpha=0.92, label=f"{p}MA",
        )
    ax_z.plot(x_idx, close_s.values.astype(float), color="#facc15", lw=PRICE_LW, zorder=5, label="股價")
    ax_z.scatter([len(close_s) - 1], [now_p_s], color="#facc15", edgecolor="white", s=95, zorder=6)

    if label_items:
        y_min, y_max = float(np.nanmin(close_s.values)), float(np.nanmax(close_s.values))
        for _, v, _ in label_items:
            y_min = min(y_min, v)
            y_max = max(y_max, v)
        span = max(y_max - y_min, 1e-6)
        min_gap = span * 0.032

        sorted_items = sorted(label_items, key=lambda item: item[1])
        placed_y = []
        last_y = -1e18
        for p, v, txt in sorted_items:
            yy = max(v, last_y + min_gap)
            placed_y.append((p, v, yy, txt))
            last_y = yy

        x_end = float(x_idx[-1])
        x_txt = x_end + max(1.5, len(x_idx) * 0.015)
        for p, v, yy, txt in placed_y:
            col = MA_COLORS[p]
            ax_z.plot([x_end, x_txt - 0.3], [v, yy], color=col, lw=0.7, alpha=0.55)
            ax_z.text(
                x_txt, yy, txt, color=col, fontsize=8.6,
                fontweight="bold" if p in (65, 260) else "normal",
                va="center", ha="left", fontproperties=fp,
            )
        ax_z.set_xlim(0, len(close_s) + max(14, int(len(close_s) * 0.24)))

    tv_url = build_tradingview_url(code_s, suffix) if code_s else ""
    title_txt = f"{code_s} 放大 MA（現價 {now_p_s:.2f}）" if code_s else f"放大 MA（現價 {now_p_s:.2f}）"
    if tv_url:
        title_txt += f"  |  TradingView: {tv_url}"
    ax_z.set_title(title_txt, color="#f8fafc", fontsize=11.5, fontweight="bold", loc="left", fontproperties=fp)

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
        loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=10.5,
        facecolor="#0f172a", edgecolor="#334155",
    )
    for txt in leg.get_texts():
        txt.set_color("#e2e8f0")
        if fp is not None:
            txt.set_fontproperties(fp)

    ax_t = fig_z.add_subplot(gs[1])
    ax_t.set_facecolor("#0b1220")
    ax_t.set_xlim(0, 1)
    ax_t.set_ylim(0, 1)
    ax_t.set_xticks([])
    ax_t.set_yticks([])
    for sp in ax_t.spines.values():
        sp.set_color("#1e293b")

    def _build_strip_items(periods):
        items = []
        for p in periods:
            s_ma = ma_series_s[p].dropna()
            if s_ma.empty:
                items.append((p, f"⚪ {p} → : -- (--)"))
            else:
                cur_v = float(s_ma.iloc[-1])
                prev_v = float(s_ma.iloc[-2]) if len(s_ma) >= 2 else cur_v
                items.append((p, format_ma_inline_label(p, cur_v, prev_v, now_p_s)))
        return items

    for row_y, row_items in [(0.72, _build_strip_items(MA_PERIODS[:7])), (0.28, _build_strip_items(MA_PERIODS[7:]))]:
        n_items = max(len(row_items), 1)
        step_x = 0.97 / n_items
        for idx_i, (p, txt_item) in enumerate(row_items):
            ax_t.text(
                0.015 + idx_i * step_x, row_y, txt_item,
                color=MA_COLORS.get(p, "#e2e8f0"), fontsize=9.2,
                fontweight="bold" if p in (65, 260) else "normal",
                va="center", ha="left", fontproperties=fp,
            )

    png_bytes = _fig_to_png_bytes(fig_z, dpi=220)
    plt.close(fig_z)
    return png_bytes


def fetch_stock_bundle(code_s: str, start_override: str = "", pref_suffix: str = ""):
    hint_d = META_HINTS.get(code_s, {})
    start_s = (start_override or "").strip() or hint_d.get("start", "2024-06-01")
    fetch_s = (pd.to_datetime(start_s) - pd.DateOffset(months=36)).strftime("%Y-%m-%d")

    close_full, src = load_price(code_s, fetch_s)
    if pref_suffix in (".TW", ".TWO") and src not in (".TW", ".TWO"):
        src = pref_suffix
    name, en_tag = resolve_stock_name(code_s, src)
    header = f"{code_s} {name}" if name != code_s else code_s

    ma_full = {p: close_full.rolling(p, min_periods=1).mean() for p in MA_PERIODS}
    close = close_full[close_full.index >= pd.to_datetime(start_s).normalize()]
    if len(close) < 2:
        close = close_full
    ma_series = {p: ma_full[p].reindex(close.index).ffill() for p in MA_PERIODS}

    now_p = float(close.iloc[-1])
    ma_now = {p: float(ma_series[p].iloc[-1]) for p in MA_PERIODS}
    above_cnt = sum(1 for p in MA_PERIODS if now_p >= ma_now[p])
    as_of = close.index[-1].strftime("%m/%d")
    p_chg = float(close.iloc[-1] / close.iloc[0] - 1)

    yoy_txt, yoy_v = "營收年增 --", None
    rev = fm_get(code_s, "TaiwanStockMonthRevenue", fetch_s)
    if not rev.empty and {"revenue_year", "revenue_month", "revenue"} <= set(rev.columns):
        rev = rev.copy()
        for col in ("revenue_year", "revenue_month", "revenue"):
            rev[col] = pd.to_numeric(rev[col], errors="coerce")
        rev = rev.dropna().sort_values(["revenue_year", "revenue_month"])
        if not rev.empty:
            last_r = rev.iloc[-1]
            yr, mo = int(last_r["revenue_year"]), int(last_r["revenue_month"])
            prev_r = rev[(rev["revenue_year"] == yr - 1) & (rev["revenue_month"] == mo)]
            if not prev_r.empty and float(prev_r.iloc[-1]["revenue"]) > 0:
                yoy_v = float(last_r["revenue"]) / float(prev_r.iloc[-1]["revenue"]) - 1
                yoy_txt = f"{mo}月營收 年增{yoy_v * 100:+.0f}%"

    margin_txt, ocf_txt = "毛利率 --", "營業現金流 --"
    eps_v, eps_g, eps_txt = None, None, "近四季 EPS --"
    fin = fm_get(code_s, "TaiwanStockFinancialStatements", fetch_s)
    if not fin.empty and {"date", "type", "value"} <= set(fin.columns):
        tbl = fin.sort_values("date").pivot_table(index="date", columns="type", values="value", aggfunc="last")
        if {"GrossProfit", "Revenue"} <= set(tbl.columns):
            gm = (pd.to_numeric(tbl["GrossProfit"], errors="coerce") / pd.to_numeric(tbl["Revenue"], errors="coerce").replace(0, np.nan) * 100).dropna().tail(3)
            if len(gm) >= 2:
                margin_txt = "毛利率 " + "→".join(f"{x:.1f}" for x in gm.values) + f"% {'▲' if gm.iloc[-1] >= gm.iloc[-2] else '▼'}"
        if "EPS" in tbl.columns:
            eps_t4 = pd.to_numeric(tbl["EPS"], errors="coerce").dropna().rolling(4).sum().dropna()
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
    per = fm_get(code_s, "TaiwanStockPER", fetch_s)
    if not per.empty and {"date", "PER"} <= set(per.columns):
        pe_s = pd.to_numeric(per.groupby(per["date"].astype(str).str[:7])["PER"].last(), errors="coerce").dropna()
        pe_s = pe_s[pe_s > 0]
        if not pe_s.empty:
            pe_v = float(pe_s.iloc[-1])
            pe_txt = f"本益比 {pe_v:.1f} 倍"
        if len(pe_s) >= 7 and pe_s.iloc[-7] > 0:
            pe_chg = float(pe_s.iloc[-1] / pe_s.iloc[-7] - 1)

    stage, stage_label, stage_reason = classify_stage(now_p, ma_now, above_cnt, yoy_v, eps_v, eps_g, pe_v, pe_chg, p_chg)
    return {
        "code": code_s, "hint": hint_d, "header": header, "en_tag": en_tag, "src": src,
        "close": close, "ma_series": ma_series, "ma_now": ma_now, "above_cnt": above_cnt,
        "now_p": now_p, "as_of": as_of, "yoy_txt": yoy_txt, "pe_txt": pe_txt,
        "margin_txt": margin_txt, "ocf_txt": ocf_txt, "eps_txt": eps_txt,
        "eps_v": eps_v, "pe_v": pe_v, "stage": stage, "stage_label": stage_label, "stage_reason": stage_reason,
    }


# ================= 第 1 區塊：代號搜尋主圖＋詳細放大圖 =================
st.markdown('<div id="top"></div>', unsafe_allow_html=True)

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
ma_mode = c4.selectbox("均線 (MA)", ["同步勾選（確認後套用）", f"全部 {MA_COUNT} 條", "65 / 260", "不顯示"], index=0)
show_factors = c5.checkbox("EPS/PE線", value=True)

confirmed_global_ma = get_confirmed_ma_periods("global")
if ma_mode.startswith("全部"):
    plot_ma_periods = list(MA_PERIODS)
elif ma_mode == "65 / 260":
    plot_ma_periods = [65, 260]
elif ma_mode == "不顯示":
    plot_ma_periods = []
else:
    plot_ma_periods = confirmed_global_ma

with st.spinner(f"載入 {code} 中..."):
    b = fetch_stock_bundle(code, custom_start)

st.link_button(f"📈 開啟 {b['header']} TradingView", build_tradingview_url(code, b["src"]))

try:
    png_top_main = build_board_figure(
        b["code"], b["header"], b["en_tag"], b["src"], b["hint"], b["close"], b["ma_series"], b["ma_now"],
        b["above_cnt"], b["now_p"], b["as_of"], b["yoy_txt"], b["pe_txt"], b["margin_txt"], b["ocf_txt"],
        b["eps_txt"], b["eps_v"], b["pe_v"], b["stage"], b["stage_label"], b["stage_reason"],
        float(pos_x), plot_ma_periods, show_factors,
    )
    render_pinchable_image(
        png_top_main, f"{code}_top_main.png", f"{code} 主圖",
        slot_key=f"top_main_{code}_{'_'.join(map(str, plot_ma_periods))}", height=640,
    )
except Exception as e:
    st.error(f"{code} 主圖出圖失敗：{e}")

st.divider()
z_col1, z_col2 = st.columns([3.5, 1.5])
z_col1.subheader(f"🔍 滿版放大 MA — {b['header']}（站上 {b['above_cnt']}/{MA_COUNT}）")
show_zoom = z_col2.checkbox("顯示滿版放大圖", value=True, key="show_zoom_full")

if show_zoom:
    active_zoom_ma = render_ma_sync_panel("global", code=code, ma_series=b["ma_series"], now_p=b["now_p"])
    zoom_periods = active_zoom_ma if ma_mode.startswith("同步勾選") else plot_ma_periods
    try:
        png_top_zoom = build_zoom_figure(b["close"], b["ma_series"], b["now_p"], zoom_periods, code_s=code, suffix=b["src"])
        render_pinchable_image(
            png_top_zoom, f"{code}_top_zoom.png", f"{code} 滿版放大 MA",
            slot_key=f"top_zoom_{code}_{'_'.join(map(str, zoom_periods))}", height=680,
        )
    except Exception as e:
        st.error(f"{code} 滿版放大 MA 出圖失敗：{e}")


# ================= 第 2 區塊：Stage 1 / Stage 2 完整看板版 =================
S1_TOKEN = st.secrets.get("FINMIND_TOKEN", "") if hasattr(st, "secrets") else ""
UI_NS = "s2_fresh_v12_clean"


def _k(name: str) -> str:
    return f"{UI_NS}_{name}"


def _reset_s1m_state(clear_cache: bool = False):
    if clear_cache:
        st.cache_data.clear()
    for k in list(st.session_state.keys()):
        if k.startswith(("s1m_", "s2_fresh_", "s2_lite_", "mkt_s", "sub_s", "pick_s", "ma_s", "fac_s", "zm_s", "dl_s")):
            st.session_state.pop(k, None)
    st.session_state[_k("start_idx_pending")] = 0


@st.cache_data(ttl=600, show_spinner=False)
def s1_fm_get(code_s: str, dataset: str, start: str) -> pd.DataFrame:
    try:
        params = {"dataset": dataset, "data_id": code_s, "start_date": start}
        if S1_TOKEN:
            params["token"] = S1_TOKEN
        r = requests.get("https://api.finmindtrade.com/api/v4/data", params=params, timeout=12)
        if not r.ok:
            return pd.DataFrame()
        payload = r.json()
        rows = payload.get("data") if isinstance(payload, dict) else []
        return pd.DataFrame(rows) if rows else pd.DataFrame()
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=86400, show_spinner=False)
def s1_load_pool(include_etf: bool = False) -> tuple[dict[str, dict], str]:
    params = {"dataset": "TaiwanStockInfo"}
    if S1_TOKEN:
        params["token"] = S1_TOKEN
    status, rows = "OK", []
    try:
        r = requests.get("https://api.finmindtrade.com/api/v4/data", params=params, timeout=25)
        if not r.ok:
            status = f"HTTP {r.status_code}"
        else:
            payload = r.json()
            rows = payload.get("data") or [] if isinstance(payload, dict) else []
            if not rows:
                status = f"空清單 ({payload.get('msg', 'no data') if isinstance(payload, dict) else '格式異常'})"
    except Exception as e:
        status = f"例外: {e}"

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
        return pool, f"退回備援清單 ({status})"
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
    px = s1_fm_get(code_s, "TaiwanStockPrice", start_dt_s)
    if not px.empty and {"date", "close"} <= set(px.columns):
        try:
            s = pd.Series(pd.to_numeric(px["close"], errors="coerce").values, index=to_naive(px["date"])).dropna()
            s = s[~s.index.duplicated(keep="last")].sort_index()
            if len(s) >= 2:
                return s, "FinMind"
        except Exception:
            pass
    return pd.Series(dtype=float), ""


def _s1_safe_last_volume(ticker_obj, vols: pd.Series):
    last_v = vols.iloc[-1]
    try:
        fv = ticker_obj.fast_info.get("last_volume")
        if fv and fv > 0:
            return fv
    except Exception:
        pass
    return last_v


@st.cache_data(ttl=300, show_spinner=False)
def s1_rt_flow(code_s: str, pref_sfx: str = ""):
    for sfx in ([pref_sfx] if pref_sfx in (".TW", ".TWO") else [".TW", ".TWO"]):
        try:
            df_i = yf.Ticker(code_s + sfx).history(period="1d", interval="5m").dropna()
            if len(df_i) < 10:
                continue
            tp = (df_i["High"] + df_i["Low"] + df_i["Close"]) / 3.0
            inflow = tp >= tp.shift(1).bfill()
            mf = tp * df_i["Volume"]
            pos, neg = mf[inflow].sum(), mf[~inflow].sum()
            tot = pos + neg if (pos + neg) != 0 else 1e-6
            return float((pos - neg) / 1e6), float(pos / tot * 100.0)
        except Exception:
            pass
    return None, None


@st.cache_data(ttl=300, show_spinner=False)
def s1_rt_vol_ratio(code_s: str, pref_sfx: str = "", win: int = 20):
    for sfx in ([pref_sfx] if pref_sfx in (".TW", ".TWO") else [".TW", ".TWO"]):
        try:
            t = yf.Ticker(code_s + sfx)
            vols = t.history(period="3mo", interval="1d")["Volume"].dropna()
            if len(vols) <= win + 1:
                continue
            ma_v = vols.iloc[-(win + 1):-1].mean()
            last_v = _s1_safe_last_volume(t, vols)
            if ma_v > 0:
                return float(last_v / ma_v)
        except Exception:
            pass
    return None


@st.cache_data(ttl=300, show_spinner=False)
def s1_rt_turnover(code_s: str, pref_sfx: str = ""):
    for sfx in ([pref_sfx] if pref_sfx in (".TW", ".TWO") else [".TW", ".TWO"]):
        try:
            t = yf.Ticker(code_s + sfx)
            info_d = t.info or {}
            sh = info_d.get("sharesOutstanding") or info_d.get("floatShares")
            if not sh or sh <= 0:
                continue
            vols = t.history(period="5d", interval="1d")["Volume"].dropna()
            if vols.empty:
                continue
            vol_v = _s1_safe_last_volume(t, vols)
            if vol_v and vol_v > 0:
                return float(vol_v / sh * 100.0)
        except Exception:
            pass
    return None


@st.cache_data(ttl=300, show_spinner=False)
def s1_est_vol_lots(code_s: str, pref_sfx: str = ""):
    now = pd.Timestamp.now(tz="Asia/Taipei")
    open_t = now.replace(hour=9, minute=0, second=0, microsecond=0)
    close_t = now.replace(hour=13, minute=30, second=0, microsecond=0)
    elapsed_min = 1.0 if now <= open_t else (270.0 if now >= close_t else max(1.0, (now - open_t).total_seconds() / 60.0))
    for sfx in ([pref_sfx] if pref_sfx in (".TW", ".TWO") else [".TW", ".TWO"]):
        try:
            t = yf.Ticker(code_s + sfx)
            vols = t.history(period="5d", interval="1d")["Volume"].dropna()
            if vols.empty:
                continue
            cur_lots = float(_s1_safe_last_volume(t, vols)) / 1000.0
            est_lots = cur_lots * (270.0 / elapsed_min)
            tier = ">=10000張" if est_lots >= 10000 else (">=5000張" if est_lots >= 5000 else "<5000張")
            return round(est_lots, 0), round(cur_lots, 0), tier
        except Exception:
            pass
    return None, None, "無資料"


def s1_sub_code(bias65: float) -> str:
    return "1-1" if bias65 < 0.05 else ("1-2" if bias65 <= 0.12 else "1-3")


def s1_classify_simple(now_p_v, ma65_v, ma260_v, above_v, yoy_v, eps_v, eps_g, pe_chg, p_chg):
    bias65 = (now_p_v / ma65_v - 1) if ma65_v > 0 else 0.0
    eps_ok = (eps_v is not None) and (eps_v > 0)
    eps_up = eps_ok and (eps_g is not None) and (eps_g >= 0.15)
    rev_surge = (yoy_v is not None) and (yoy_v >= 0.25)
    ma_bull = (above_v >= 8) and (now_p_v >= ma65_v) and (ma65_v >= ma260_v)
    if eps_up and ma_bull and (pe_chg is None or pe_chg >= -0.15):
        return 2, "主升段（雙引擎）"
    if eps_up and pe_chg is not None and pe_chg < -0.15:
        return 3, "末升段（估值壓縮）"
    if (eps_v is not None and eps_v < 0) or ((rev_surge or p_chg >= 0.35 or bias65 >= 0.15) and above_v >= 6):
        return 1, "初升段（題材/估值先行）"
    if above_v <= 4 or (now_p_v < ma260_v and bias65 < -0.05):
        return 4, "空頭／整理觀察"
    return 4, "待核對（財報缺漏防呆）"


def s1_screen_batch(pool, workers, cfg, progress_cb=None):
    codes = list(pool.keys())
    stats = {
        "上市總數": sum(1 for v in pool.values() if v["market"] == "TWSE"),
        "上櫃總數": sum(1 for v in pool.values() if v["market"] == "TPEX"),
        "Stage1上市": 0, "Stage1上櫃": 0, "Stage2上市": 0, "Stage2上櫃": 0,
    }
    if not codes:
        return pd.DataFrame(), stats
    start_dt_s = (pd.Timestamp.today() - pd.Timedelta(days=840)).strftime("%Y-%m-%d")
    rows, done = [], 0
    allowed_stages = set(cfg.get("stages", {1, 2}))

    def _job(code_s):
        meta = pool[code_s]
        est_lots, cur_lots, vol_tier = s1_est_vol_lots(code_s, meta["suffix"])
        if cfg.get("min_est_lots", 0) > 0 and (est_lots is None or est_lots < cfg["min_est_lots"]):
            return None
        s, src = s1_load_close(code_s, start_dt_s, meta["suffix"])
        if s.empty or len(s) < 80:
            return None
        now_p_v = float(s.iloc[-1])
        ma65_v = float(s.rolling(65, min_periods=1).mean().iloc[-1])
        ma260_v = float(s.rolling(260, min_periods=1).mean().iloc[-1])
        above_v = sum(1 for p in MA_PERIODS if now_p_v >= float(s.rolling(p, min_periods=1).mean().iloc[-1]))
        bias_pct = (now_p_v / ma65_v - 1) * 100 if ma65_v > 0 else 0.0
        win_s = s.tail(min(len(s), 250))
        p_chg = float(win_s.iloc[-1] / win_s.iloc[0] - 1) if float(win_s.iloc[0]) > 0 else 0.0

        yoy_v = None
        rev = s1_fm_get(code_s, "TaiwanStockMonthRevenue", start_dt_s)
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

        eps_v, eps_g = None, None
        fin = s1_fm_get(code_s, "TaiwanStockFinancialStatements", start_dt_s)
        if not fin.empty and {"date", "type", "value"} <= set(fin.columns):
            tbl = fin.sort_values("date").pivot_table(index="date", columns="type", values="value", aggfunc="last")
            if "EPS" in tbl.columns:
                eps_t4 = pd.to_numeric(tbl["EPS"], errors="coerce").dropna().rolling(4).sum().dropna()
                if not eps_t4.empty:
                    eps_v = float(eps_t4.iloc[-1])
                if len(eps_t4) >= 5 and eps_t4.iloc[-5] > 0:
                    eps_g = float(eps_t4.iloc[-1] / eps_t4.iloc[-5] - 1)

        pe_chg = None
        per = s1_fm_get(code_s, "TaiwanStockPER", start_dt_s)
        if not per.empty and {"date", "PER"} <= set(per.columns):
            pe_s = pd.to_numeric(per.groupby(per["date"].astype(str).str[:7])["PER"].last(), errors="coerce").dropna()
            pe_s = pe_s[pe_s > 0]
            if len(pe_s) >= 7 and pe_s.iloc[-7] > 0:
                pe_chg = float(pe_s.iloc[-1] / pe_s.iloc[-7] - 1)

        stage_v, label_v = s1_classify_simple(now_p_v, ma65_v, ma260_v, above_v, yoy_v, eps_v, eps_g, pe_chg, p_chg)
        if stage_v not in allowed_stages:
            return None
        if cfg["use_bias65"] and not (cfg["bias_min"] <= bias_pct <= cfg["bias_max"]):
            return None
        chg_1d = float((now_p_v / s.iloc[-2] - 1) * 100) if len(s) >= 2 and s.iloc[-2] > 0 else 0.0
        chg_5d = float((now_p_v / s.iloc[-6] - 1) * 100) if len(s) >= 6 and s.iloc[-6] > 0 else 0.0
        if cfg["use_heat"] and not ((chg_1d >= cfg["heat_min"]) or (chg_5d >= cfg["heat_min"] * 2)):
            return None
        turn = s1_rt_turnover(code_s, meta["suffix"]) if cfg["use_turn"] else None
        if cfg["use_turn"] and (turn is None or turn < cfg["turn_min"]):
            return None
        _, ratio_mf = s1_rt_flow(code_s, meta["suffix"]) if cfg["use_flow"] else (None, None)
        if cfg["use_flow"] and (ratio_mf is None or ratio_mf < cfg["flow_min"]):
            return None
        vr = s1_rt_vol_ratio(code_s, meta["suffix"], cfg["vol_win"]) if cfg["use_vol"] else None
        if cfg["use_vol"] and (vr is None or vr < cfg["vol_min"]):
            return None

        sub_code = s1_sub_code(bias_pct / 100) if stage_v == 1 else ("2-2" if above_v >= 10 else "2-1")
        four_info = build_four_layer_row_info(
            stage_v=stage_v,
            sub_code=sub_code,
            label_v=label_v,
            above_v=above_v,
            bias_pct=bias_pct,
            now_p_v=now_p_v,
            ma65_v=ma65_v,
            ma260_v=ma260_v,
            eps_v=eps_v,
        )

        return {
            "階段": f"Stage {stage_v}",
            "代號": code_s,
            "名稱": meta["name"],
            "市場": meta["market_zh"],
            "細分": sub_code,
            "子階段": label_v,
            "簡單說": four_info["簡單說"],
            "圖面判定": four_info["圖面判定"],
            "均線結構": four_info["均線結構"],
            "結論提醒": four_info["結論提醒"],
            "現價": round(now_p_v, 2),
            "MA站數": f"{above_v}/{MA_COUNT}",
            "65MA乖離%": round(bias_pct, 1),
            "1日%": round(chg_1d, 1),
            "5日%": round(chg_5d, 1),
            "現量(張)": cur_lots,
            "預估量(張)": est_lots,
            "量能關卡": vol_tier,
            "週轉%": round(turn, 2) if turn is not None else None,
            "買盤%": round(ratio_mf, 1) if ratio_mf is not None else None,
            "量比": round(vr, 2) if vr is not None else None,
            "來源": src,
            "TradingView": build_tradingview_url(code_s, meta["suffix"]),
        }

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_job, c): c for c in codes}
        for f in as_completed(futs):
            done += 1
            if progress_cb and (done % 15 == 0 or done == len(codes)):
                progress_cb(done, len(codes))
            try:
                r = f.result()
            except Exception:
                r = None
            if r:
                rows.append(r)
                k = f"{r['階段'].replace(' ', '')}{r['市場']}"
                if k in stats:
                    stats[k] += 1
    if not rows:
        return pd.DataFrame(), stats
    return pd.DataFrame(rows).sort_values(["階段", "65MA乖離%", "代號"]).reset_index(drop=True), stats


def render_stock_suite_full(
    target_code,
    pref_suffix="",
    ma_mode_val="同步勾選（確認後套用）",
    show_factors_val=True,
    show_zoom_val=True,
    panel_key="main",
    forced_stage: int | None = None,
    forced_sub_label: str = "",
):
    code_s = str(target_code).strip().upper().replace(".TW", "").replace(".TWO", "")
    if not code_s:
        return
    confirmed_global_ma = get_confirmed_ma_periods("global")
    if ma_mode_val.startswith("全部"):
        plot_ma = list(MA_PERIODS)
    elif ma_mode_val == "65 / 260":
        plot_ma = [65, 260]
    elif ma_mode_val == "不顯示":
        plot_ma = []
    else:
        plot_ma = confirmed_global_ma

    b_s = fetch_stock_bundle(code_s, pref_suffix=pref_suffix)
    pos_val = float(b_s["hint"].get("pos_x", 2.60))

    stage_to_draw = forced_stage if forced_stage in (1, 2, 3, 4) else b_s["stage"]
    bias65_val = (b_s["now_p"] / b_s["ma_now"].get(65, 1) - 1) if b_s["ma_now"].get(65, 0) > 0 else 0.0
    sub_txt = get_stage_sub(stage_to_draw, bias65_val, b_s["above_cnt"], b_s["now_p"], b_s["ma_now"].get(260, 1))
    if forced_stage in (1, 2, 3, 4) and forced_stage != b_s["stage"]:
        stage_label_draw = f"掃描判定 S{forced_stage}（{forced_sub_label or sub_txt}）"
        stage_reason_draw = f"圖面財報/均線另判 S{b_s['stage']}（動能/題材與獲利時間差）"
    else:
        stage_label_draw = b_s["stage_label"]
        stage_reason_draw = b_s["stage_reason"]

    try:
        png_main = build_board_figure(
            b_s["code"], b_s["header"], b_s["en_tag"], b_s["src"], b_s["hint"], b_s["close"], b_s["ma_series"], b_s["ma_now"],
            b_s["above_cnt"], b_s["now_p"], b_s["as_of"], b_s["yoy_txt"], b_s["pe_txt"], b_s["margin_txt"], b_s["ocf_txt"],
            b_s["eps_txt"], b_s["eps_v"], b_s["pe_v"], stage_to_draw, stage_label_draw, stage_reason_draw,
            pos_val, plot_ma, show_factors_val,
        )
        render_pinchable_image(
            png_main, f"{code_s}_{panel_key}_board.png", f"{code_s} 四階段看板",
            slot_key=f"{panel_key}_board_{code_s}_{'_'.join(map(str, plot_ma))}", height=640,
        )
    except Exception as e:
        st.error(f"{code_s} 四階段看板出圖失敗：{e}")

    if show_zoom_val:
        st.subheader(f"🔍 滿版放大 MA — {b_s['header']}（站上 {b_s['above_cnt']}/{MA_COUNT}）")
        active_zoom_ma = render_ma_sync_panel("global", code=f"{panel_key}_{code_s}", ma_series=b_s["ma_series"], now_p=b_s["now_p"])
        zoom_periods = active_zoom_ma if ma_mode_val.startswith("同步勾選") else plot_ma

        ma_spans = []
        for p in MA_PERIODS:
            s_ma = b_s["ma_series"][p].dropna()
            col_hex = MA_COLORS[p]
            if s_ma.empty:
                txt_lbl = f"⚪ {p} → : -- (--)"
            else:
                cur_v = float(s_ma.iloc[-1])
                prev_v = float(s_ma.iloc[-2]) if len(s_ma) >= 2 else cur_v
                txt_lbl = format_ma_inline_label(p, cur_v, prev_v, b_s["now_p"])
            alpha_css = "opacity:1.0;" if p in zoom_periods else "opacity:0.35;"
            ma_spans.append(f"<span style='color:{col_hex};font-weight:700;margin-right:14px;{alpha_css}'>{txt_lbl}</span>")
        st.markdown(
            f"<div style='white-space:nowrap;overflow-x:auto;padding:4px 0;font-size:0.95rem;'>{''.join(ma_spans)}</div>",
            unsafe_allow_html=True,
        )

        try:
            png_zoom = build_zoom_figure(b_s["close"], b_s["ma_series"], b_s["now_p"], zoom_periods, code_s=code_s, suffix=b_s["src"])
            render_pinchable_image(
                png_zoom, f"{code_s}_{panel_key}_zoom.png", f"{code_s} 滿版 MA",
                slot_key=f"{panel_key}_zoom_{code_s}_{'_'.join(map(str, zoom_periods))}", height=680,
            )
        except Exception as e:
            st.error(f"{code_s} 滿版放大 MA 出圖失敗：{e}")


def render_stage_panel_full(df_part: pd.DataFrame, stage_tag: str, key_sfx: str):
    if df_part.empty:
        st.info(f"目前沒有符合 {stage_tag} 的股票。")
        return
    c_m, c_s = st.columns(2)
    mkt_p = c_m.radio("市場", ["全部", "上市", "上櫃"], horizontal=True, key=_k(f"mkt_{key_sfx}"))
    sub_opts = ["全部"] + sorted(df_part["細分"].dropna().unique().tolist())
    sub_p = c_s.radio("細分", sub_opts, horizontal=True, key=_k(f"sub_{key_sfx}"))
    view_p = df_part.copy()
    if mkt_p != "全部":
        view_p = view_p[view_p["市場"] == mkt_p]
    if sub_p != "全部":
        view_p = view_p[view_p["細分"] == sub_p]

    view_mode = st.radio(
        "表格欄位模式",
        ["四層融合（推薦）", "精簡核心", "全部欄位"],
        horizontal=True,
        key=_k(f"colmode_{key_sfx}"),
    )
    if view_mode == "精簡核心":
        keep_cols = [c for c in ["階段", "代號", "名稱", "細分", "簡單說", "結論提醒", "現價", "65MA乖離%", "TradingView"] if c in view_p.columns]
        tbl_view = view_p[keep_cols]
    elif view_mode == "四層融合（推薦）":
        keep_cols = [
            c for c in [
                "階段", "代號", "名稱", "市場", "細分",
                "簡單說", "圖面判定", "均線結構", "結論提醒",
                "現價", "65MA乖離%", "預估量(張)", "TradingView",
            ]
            if c in view_p.columns
        ]
        tbl_view = view_p[keep_cols]
    else:
        tbl_view = view_p

    st.caption(f"{stage_tag} 共 {len(df_part)} 檔（目前顯示 {len(view_p)} 檔）")
    st.dataframe(
        tbl_view,
        use_container_width=True,
        column_config={"TradingView": st.column_config.LinkColumn("TradingView", display_text="開啟圖表")} if "TradingView" in tbl_view.columns else None,
    )
    if not view_p.empty:
        tv_list = [f"{'TPEX' if (str(r.get('來源', '')).strip() == '.TWO' or r.get('市場') == '上櫃') else 'TWSE'}:{str(r['代號']).strip()}" for _, r in view_p.iterrows()]
        st.code(",".join(tv_list), language="text")
        pick_opts = [f"{r['代號']} {r['名稱']}（{r['細分']}）" for _, r in view_p.iterrows()]
        picked = st.selectbox(f"{stage_tag} 內嵌看圖", pick_opts, key=_k(f"pick_{key_sfx}"))
        p_code = str(picked.split(" ")[0]).strip()
        matched = view_p[view_p["代號"].astype(str).str.strip() == p_code]
        p_row = matched.iloc[0] if not matched.empty else view_p.iloc[0]
        p_sfx = str(p_row.get("來源", ".TW")).strip()
        if p_sfx not in (".TW", ".TWO"):
            p_sfx = ".TWO" if p_row["市場"] == "上櫃" else ".TW"
        stage_str = str(p_row.get("階段", "")).strip()
        forced_st = 2 if stage_str == "Stage 2" else (1 if stage_str == "Stage 1" else None)
        st.caption(
            f"表格判定：{stage_str}｜{p_row.get('細分', '')}｜{p_row.get('圖面判定', '')}｜"
            f"{p_row.get('均線結構', '')}｜{p_row.get('結論提醒', '')}"
        )
        c_tv, c_top = st.columns([2, 1])
        c_tv.link_button("開 TradingView", build_tradingview_url(p_code, p_sfx))
        c_top.markdown('<a href="#top" style="display:inline-block;padding:8px 12px;background:#0f172a;color:#e2e8f0;border:1px solid #334155;border-radius:8px;text-decoration:none;">⬆️ 回頂部</a>', unsafe_allow_html=True)
        o1, o2, o3 = st.columns(3)
        ma_m = o1.selectbox("均線 (MA)", ["同步勾選（確認後套用）", f"全部 {MA_COUNT} 條", "65 / 260", "不顯示"], index=0, key=_k(f"ma_{key_sfx}"))
        show_f = o2.toggle("EPS/PE線", value=True, key=_k(f"fac_{key_sfx}"))
        show_z = o3.toggle("滿版放大圖", value=True, key=_k(f"zm_{key_sfx}"))
        render_stock_suite_full(
            p_code, p_sfx, ma_mode_val=ma_m, show_factors_val=show_f, show_zoom_val=show_z,
            panel_key=key_sfx, forced_stage=forced_st, forced_sub_label=str(p_row.get("子階段", "")),
        )
    st.download_button(f"下載 {stage_tag} CSV", view_p.to_csv(index=False).encode("utf-8-sig"), file_name=f"{key_sfx}_full.csv", mime="text/csv", key=_k(f"dl_{key_sfx}"))


st.divider()
st.session_state.setdefault(_k("start_idx"), 0)
st.header("🌐 Stage 1 / Stage 2 分批掃描器")
s1_workers = st.slider("併發數", 1, 6, 3, key=_k("workers"))
if st.button("清快取重抓", key=_k("reset_all")):
    _reset_s1m_state(clear_cache=True)
    st.rerun()
s1_inc_etf = st.session_state.get(_k("inc_etf"), False)
s1_pool, s1_pool_status = s1_load_pool(s1_inc_etf)
s1_total_pool = len(s1_pool)
st.caption(f"清單來源：{s1_pool_status}")
s1_target_stage = st.radio("掃描目標階段", ["Stage 1 + 2", "Stage 1", "Stage 2"], index=0, horizontal=True, key=_k("stage"))
stage_map = {"Stage 1": {1}, "Stage 2": {2}, "Stage 1 + 2": {1, 2}}
s1_min_est_lots = st.radio("第一關：預估量硬門檻", [5000, 10000, 0], format_func=lambda x: "不限" if x == 0 else f"預估量 >= {x:,} 張", index=0, horizontal=True, key=_k("min_lots"))
s1_use_bias65 = st.checkbox("勾選：65MA 乖離率", value=True, key=_k("use_bias65"))
s1_use_turn = st.checkbox("勾選：即時週轉率", value=False, key=_k("use_turn"))
s1_use_heat = st.checkbox("勾選：高熱度動能", value=False, key=_k("use_heat"))
s1_use_flow = st.checkbox("勾選：即時資金流", value=False, key=_k("use_flow"))
s1_use_vol = st.checkbox("勾選：量能爆量突破", value=False, key=_k("use_vol"))
with st.expander("門檻設定", expanded=False):
    s1_inc_etf = st.checkbox("包含 ETF", value=s1_inc_etf, key=_k("inc_etf"))
    s1_bias_min, s1_bias_max = st.slider("65MA 乖離%", -30.0, 50.0, (-10.0, 30.0), disabled=not s1_use_bias65, key=_k("bias"))
    s1_heat_min = st.number_input("高熱度單日漲幅%", 0.0, 50.0, 5.0, disabled=not s1_use_heat, key=_k("heat"))
    s1_turn_min = st.number_input("週轉率門檻%", 0.0, 100.0, 3.0, disabled=not s1_use_turn, key=_k("turn"))
    s1_flow_min = st.number_input("買盤力道門檻%", 0.0, 100.0, 55.0, disabled=not s1_use_flow, key=_k("flow"))
    s1_vol_min = st.number_input("量比門檻", 0.1, 20.0, 1.5, disabled=not s1_use_vol, key=_k("vol"))
    s1_vol_win = st.number_input("均量週期", 1, 60, 20, disabled=not s1_use_vol, key=_k("vol_win"))
s1_batch_size = st.selectbox("每批掃描檔數", [500, 300, 800, s1_total_pool], index=0, key=_k("batch_size"))
s1_max_start = max(0, s1_total_pool - 1)
pending_start = st.session_state.pop(_k("start_idx_pending"), None)
if pending_start is not None:
    st.session_state[_k("start_idx")] = min(max(0, int(pending_start)), s1_max_start)
elif int(st.session_state.get(_k("start_idx"), 0)) > s1_max_start:
    st.session_state[_k("start_idx")] = 0
s1_start_idx = st.number_input("從第幾檔開始（0 為頭）", min_value=0, max_value=s1_max_start, value=int(st.session_state.get(_k("start_idx"), 0)), key=_k("start_idx"), step=500)
s1_items = list(s1_pool.items())
s1_scan_pool = dict(s1_items[int(s1_start_idx) : int(s1_start_idx) + int(s1_batch_size)])
s1_end_idx = int(s1_start_idx) + len(s1_scan_pool)
st.caption(f"本批範圍：{int(s1_start_idx)} ～ {s1_end_idx} / 共 {s1_total_pool} 檔")
s1_run_batch = st.button("掃描本批並合併", key=_k("run_batch"))
s1_next_batch = st.button("跳下一批（+500）", key=_k("next_batch"))
s1_clear_merged = st.button("清空已合併結果", key=_k("clear_merged"))
if s1_next_batch:
    nxt = int(s1_start_idx) + 500
    st.session_state[_k("start_idx_pending")] = nxt if nxt < s1_total_pool else 0
    st.rerun()
if s1_clear_merged:
    _reset_s1m_state(clear_cache=False)
    st.rerun()
if s1_run_batch:
    s1_prog = st.progress(0.0, text="本批掃描中...")
    df_b, st_b = s1_screen_batch(
        s1_scan_pool,
        s1_workers,
        {
            "stages": stage_map[s1_target_stage],
            "min_est_lots": int(s1_min_est_lots),
            "use_bias65": s1_use_bias65,
            "bias_min": s1_bias_min,
            "bias_max": s1_bias_max,
            "use_heat": s1_use_heat,
            "heat_min": s1_heat_min,
            "use_turn": s1_use_turn,
            "turn_min": s1_turn_min,
            "use_flow": s1_use_flow,
            "flow_min": s1_flow_min,
            "use_vol": s1_use_vol,
            "vol_min": s1_vol_min,
            "vol_win": int(s1_vol_win),
        },
        lambda d, t: s1_prog.progress(min(d / t, 1.0), text=f"本批進度：{d} / {t}"),
    )
    s1_prog.empty()
    if df_b is None or df_b.empty:
        st.warning("本批沒有符合條件的股票（可能被量能或階段門檻濾掉）。")
    prev_b = st.session_state.get(_k("merged_df"))
    merged_b = (
        pd.concat([prev_b, df_b], ignore_index=True).drop_duplicates(subset=["代號"], keep="last")
        if isinstance(prev_b, pd.DataFrame) and not prev_b.empty
        else df_b
    )
    st.session_state[_k("merged_df")] = merged_b.sort_values(["階段", "65MA乖離%", "代號"]).reset_index(drop=True) if isinstance(merged_b, pd.DataFrame) and not merged_b.empty else merged_b
    st.session_state[_k("stats")] = st_b
    done_b = set(st.session_state.get(_k("done_batches"), []))
    done_b.add(f"{int(s1_start_idx)}-{s1_end_idx}")
    st.session_state[_k("done_batches")] = sorted(done_b)

done_b = st.session_state.get(_k("done_batches"), [])
if done_b:
    st.caption("已完成批次：" + "、".join(done_b))
st_b = st.session_state.get(_k("stats"))
if st_b:
    sm1, sm2, sm3, sm4 = st.columns(4)
    sm1.metric("本批上市", st_b["上市總數"])
    sm2.metric("本批上櫃", st_b["上櫃總數"])
    sm3.metric("S1 上/櫃", f"{st_b['Stage1上市']} / {st_b['Stage1上櫃']}")
    sm4.metric("S2 上/櫃", f"{st_b['Stage2上市']} / {st_b['Stage2上櫃']}")

merged_b = st.session_state.get(_k("merged_df"))
if isinstance(merged_b, pd.DataFrame) and not merged_b.empty:
    stage_col = merged_b["階段"].astype(str).str.strip() if "階段" in merged_b.columns else pd.Series([""] * len(merged_b))
    df_s1 = merged_b[stage_col == "Stage 1"].copy()
    df_s2 = merged_b[stage_col == "Stage 2"].copy()
    st.caption(f"合併表總數：{len(merged_b)} 檔｜S1：{len(df_s1)} 檔｜S2：{len(df_s2)} 檔")
    _tabs = st.tabs([f"Stage 1 飆股／初升段（{len(df_s1)}）", f"Stage 2 主升段（{len(df_s2)}）"])
    with _tabs[0]:
        render_stage_panel_full(df_s1, "Stage 1", "s1")
    with _tabs[1]:
        render_stage_panel_full(df_s2, "Stage 2", "s2")
else:
    st.info("目前尚未有合併掃描結果（或本批篩選後為 0 檔）。")

