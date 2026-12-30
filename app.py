from concurrent.futures import ThreadPoolExecutor, as_completed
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
        "start": "2023
