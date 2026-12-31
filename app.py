import base64
import io
import logging
import os
import time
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


def _save_and_open_tab_button(png_bytes: bytes, filename: str, label: str):
    b64 = base64.b64encode(png_bytes).decode("utf-8")
    # 直接將 PNG 以 base64 塞進新分頁，不依賴 static/ 路徑，避免空白或 404
    html = f"""
    <div style="margin:6px 0;">
      <button onclick="
        const w = window.open('', '_blank');
        if (w) {{
          w.document.write(
            '<html><head><title>{filename}</title></head>' +
            '<body style=\"margin:0;background:#070b14;display:flex;justify-content:center;align-items:flex-start;\">' +
            '<img src=\"data:image/png;base64,{b64}\" style=\"max-width:100%;height:auto;\"/>' +
            '</body></html>'
          );
          w.document.close();
        }}
      " style="width:100%;padding:11px 14px;background:#1e293b;color:#f8fafc;border:1px solid #475569;border-radius:10px;font-size:15px;font-weight:700;cursor:pointer;">
        🖼️ {label}
      </button>
    </div>
    """
    components.html(html, height=58)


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


def get_stage_sub(stage: int, bias65: float, above_cnt: int, now_p: float,
