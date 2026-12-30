from concurrent.futures import ThreadPoolExecutor, as_completed
import logging
import os
import traceback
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

st.set_page_config(
    page_title="線＋財＋數據＋MA＋即時Stage1", layout="wide"
)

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


def get_finmind_token() -> str:
    try:
        val = st.secrets.get("FINMIND_TOKEN", "")
        return str(val).strip() if val else ""
    except Exception:
        return ""


FINMIND_TOKEN = get_finmind_token()


def to_naive(idx):
    dt = pd.to_datetime(idx, errors="coerce")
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
        if not resp.ok:
            return pd.DataFrame()
        payload = resp.json()
        rows = payload.get("data", []) if isinstance(payload
