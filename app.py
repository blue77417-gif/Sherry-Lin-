from concurrent.futures import ThreadPoolExecutor, as_completed
import logging
import os
import warnings

import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
import numpy as np
import pandas as pd
import requests
import streamlit as st
import yfinance as yf

logging.getLogger("yfinance").setLevel(logging.CRITICAL)
warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="線＋財＋數據＋MA＋即時Stage1",
    layout="wide",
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

FINMIND_TOKEN = (
    st.secrets.get("FINMIND_TOKEN", "") if hasattr(st, "secrets") else ""
)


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
            "https://api.finmindtrade.com/api/v4/data",
            params=params,
            timeout=12,
        )
        if not resp.ok:
            return pd.DataFrame()
        payload = resp.json()
        rows = payload.get("data", []) if isinstance(payload, dict) else []
        if not isinstance(rows, list) or not rows:
            return pd.DataFrame()
        df = pd.DataFrame(rows)
        return df.loc[:, ~df.columns.duplicated()]
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=86400, show_spinner=False)
def load_all_tw_stocks(
    include_etf: bool = False,
) -> tuple[dict[str, dict], str]:
    params = {"dataset": "TaiwanStockInfo"}
    if FINMIND_TOKEN:
        params["token"] = FINMIND_TOKEN
    status_msg = "OK"
    rows = []
    try:
        resp = requests.get(
            "https://api.finmindtrade.com/api/v4/data",
            params=params,
            timeout=25,
        )
        if not resp.ok:
            status_msg = f"HTTP {resp.status_code}"
        else:
            payload = resp.json()
            if isinstance(payload, dict):
                rows = payload.get("data") or []
                if not rows:
                    status_msg = f"空清單 ({payload.get('msg', 'no data')})"
            else:
                status_msg = "非預期回傳格式"
    except Exception as e:
        status_msg = f"例外: {e}"

    pool: dict[str, dict] = {}
    for r in rows:
        if not isinstance(r, dict):
            continue
        sid = str(r.get("stock_id", "")).strip().upper()
        name = str(r.get("stock_name", "")).strip()
        raw_type = str(r.get("type", "")).strip().upper()
        if raw_type in ("TWSE", "上市"):
            mkt, suffix, mkt_zh = "TWSE", ".TW", "上市"
        elif raw_type in ("TPEX", "上櫃"):
            mkt, suffix, mkt_zh = "TPEX", ".TWO", "上櫃"
        else:
            continue
        if not sid or not name:
            continue
        is_common_4d = (
            sid.isdigit() and len(sid) == 4 and not sid.startswith("00")
        )
        is_etf = include_etf and sid.startswith("00")
        if is_common_4d or is_etf:
            pool[sid] = {
                "name": name,
                "market": mkt,
                "market_zh": mkt_zh,
                "suffix": suffix,
            }

    if not pool:
        for sid, name in CN.items():
            pool[sid] = {
                "name": name,
                "market": "TWSE",
                "market_zh": "上市",
                "suffix": ".TW",
            }
        return pool, f"退回備援清單 ({status_msg})"
    return pool, f"完整清單 ({len(pool)} 檔)"


def resolve_query_to_code(query: str, pool: dict[str, dict]) -> str:
    q = (
        (query or "")
        .strip()
        .upper()
        .replace(".TW", "")
        .replace(".TWO", "")
    )
    if not q:
        return "7767"
    if q in pool or q in CN:
        return q
    for sid, meta in pool.items():
        if meta["name"].upper() == q:
            return sid
    for sid, name in CN.items():
        if name.upper() == q:
            return sid
    for sid, meta in pool.items():
        if q in meta["name"].upper():
            return sid
    for sid, name in CN.items():
        if q in name.upper():
            return sid
    return q


@st.cache_data(ttl=86400, show_spinner=False)
def fetch_yf_en_name(code: str, suffix: str) -> str:
    order = [suffix] if suffix in (".TW", ".TWO") else [".TW", ".TWO"]
    for sfx in order:
        try:
            t = yf.Ticker(code + sfx)
            info_dict = t.info or {}
            sname = (
                info_dict.get("shortName") or info_dict.get("longName") or ""
            ).strip()
            if sname:
                return f"{code}{sfx} · {sname}"
        except Exception:
            pass
    return f"{code}{suffix}" if suffix in (".TW", ".TWO") else code


def resolve_stock_name(
    code: str, suffix: str = "", pool: dict | None = None
) -> tuple[str, str]:
    if pool is None:
        pool, _ = load_all_tw_stocks(include_etf=True)
    zh_name = pool.get(code, {}).get("name") or CN.get(code, code)
    en_tag = fetch_yf_en_name(code, suffix)
    return zh_name, en_tag


@st.cache_data(ttl=600, show_spinner=False)
def load_price(code: str, fetch_dt: str, preferred_suffix: str = ""):
    order = [preferred_suffix] if preferred_suffix in (".TW", ".TWO") else []
    for sfx in (".TW", ".TWO"):
        if sfx not in order:
            order.append(sfx)
    for suffix in order:
        try:
            hist_df = yf.Ticker(code + suffix).history(
                start=fetch_dt, auto_adjust=True
            )
            if (
                isinstance(hist_df, pd.DataFrame)
                and not hist_df.empty
                and "Close" in hist_df.columns
            ):
                hist = hist_df["Close"].dropna()
                hist.index = to_naive(hist.index)
                hist = hist[~hist.index.duplicated(keep="last")].sort_index()
                if len(hist) >= 2:
                    return hist, suffix
        except Exception:
            pass

    px = fm_get(code, "TaiwanStockPrice", fetch_dt)
    if not px.empty and {"date", "close"} <= set(px.columns):
        try:
            close_col = px["close"]
            if isinstance(close_col, pd.DataFrame):
                close_col = close_col.iloc[:, 0]
            date_col = px["date"]
            if isinstance(date_col, pd.DataFrame):
                date_col = date_col.iloc[:, 0]
            vals = pd.to_numeric(close_col, errors="coerce")
            idx = to_naive(date_col)
            s = pd.Series(np.asarray(vals, dtype=float), index=idx).dropna()
            s = s[s.index.notna()]
            s = s[~s.index.duplicated(keep="last")].sort_index()
            if len(s) >= 2:
                return s, "FinMind"
        except Exception:
            pass

    idx = pd.date_range(fetch_dt, periods=120, freq="B")
    return pd.Series(np.linspace(90, 130, len(idx)), index=idx), "備援線"


@st.cache_data(ttl=300, show_spinner=False)
def load_realtime_capital_flow(code: str, preferred_suffix: str = ""):
    order = [preferred_suffix] if preferred_suffix in (".TW", ".TWO") else []
    for sfx in (".TW", ".TWO"):
        if sfx not in order:
            order.append(sfx)
    for suffix in order:
        try:
            df_5m = (
                yf.Ticker(code + suffix)
                .history(period="1d", interval="5m")
                .dropna()
            )
            if len(df_5m) < 10:
                continue
            tp = (df_5m["High"] + df_5m["Low"] + df_5m["Close"]) / 3.0
            prev_tp = tp.shift(1).bfill()
            is_inflow = tp >= prev_tp
            if not is_inflow.iloc[0] and "Open" in df_5m:
                is_inflow.iloc[0] = df_5m["Close"].iloc[0] >= df_5m["Open"].iloc[0]
            mf = tp * df_5m["Volume"]
            pos_mf = mf[is_inflow].sum()
            neg_mf = mf[~is_inflow].sum()
            total_mf = pos_mf + neg_mf if (pos_mf + neg_mf) != 0 else 1e-6
            inflow_ratio = float((pos_mf / total_mf) * 100.0)
            net_inflow_m = float((pos_mf - neg_mf) / 1e6)
            return net_inflow_m, inflow_ratio
        except Exception:
            pass
    return None, None


@st.cache_data(ttl=300, show_spinner=False)
def load_realtime_volume_ratio(
    code: str, preferred_suffix: str = "", ma_window: int = 20
):
    order = [preferred_suffix] if preferred_suffix in (".TW", ".TWO") else []
    for sfx in (".TW", ".TWO"):
        if sfx not in order:
            order.append(sfx)
    for suffix in order:
        try:
            t = yf.Ticker(code + suffix)
            hist = t.history(period="3mo", interval="1d")
            if hist.empty or "Volume" not in hist:
                continue
            vols = hist["Volume"].dropna()
