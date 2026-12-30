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
            "https://api.finmindtrade.com/api/v4/data", params=params, timeout=12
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
def load_all_tw_stocks(include_etf: bool = False) -> dict[str, dict]:
    params = {"dataset": "TaiwanStockInfo"}
    if FINMIND_TOKEN:
        params["token"] = FINMIND_TOKEN
    try:
        resp = requests.get(
            "https://api.finmindtrade.com/api/v4/data", params=params, timeout=25
        )
        payload = resp.json() if resp.ok else {}
        rows = payload.get("data", []) if isinstance(payload, dict) else []
    except Exception:
        rows = []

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
        is_common_4d = sid.isdigit() and len(sid) == 4 and not sid.startswith("00")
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
    return pool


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
    pool = pool or load_all_tw_stocks(include_etf=True)
    zh_name = pool.get(code, {}).get("name") or CN.get(code, code)
    en_tag = fetch_yf_en_name(code, suffix)
    return zh_name, en_tag


@st.cache_data(ttl=600, show_spinner=False)
def load_price(code: str, fetch_dt: str, preferred_suffix: str = ""):
    order = (
        [preferred_suffix] if preferred_suffix in (".TW", ".TWO") else []
    )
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
                hist = (
                    hist[~hist.index.duplicated(keep="last")].sort_index()
                )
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
            s = pd.Series(
                np.asarray(vals, dtype=float), index=idx
            ).dropna()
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
    order = (
        [preferred_suffix] if preferred_suffix in (".TW", ".TWO") else []
    )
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
    order = (
        [preferred_suffix] if preferred_suffix in (".TW", ".TWO") else []
    )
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
            if len(vols) <= ma_window + 1:
                continue
            vol_ma = vols.iloc[-(ma_window + 1) : -1].mean()
            last_vol = vols.iloc[-1]
            try:
                fast_v = t.fast_info.get("last_volume")
                if fast_v and fast_v > 0:
                    last_vol = fast_v
            except Exception:
                pass
            if vol_ma <= 0:
                return None
            return float(last_vol / vol_ma)
        except Exception:
            pass
    return None


@st.cache_data(ttl=300, show_spinner=False)
def load_realtime_turnover_rate(code: str, preferred_suffix: str = ""):
    order = (
        [preferred_suffix] if preferred_suffix in (".TW", ".TWO") else []
    )
    for sfx in (".TW", ".TWO"):
        if sfx not in order:
            order.append(sfx)
    for suffix in order:
        try:
            t = yf.Ticker(code + suffix)
            info = t.info or {}
            shares = info.get("sharesOutstanding") or info.get("floatShares")
            if not shares or shares <= 0:
                continue
            vol = t.fast_info.get("last_volume")
            if not vol or vol <= 0:
                hist = t.history(period="5d", interval="1d")
                if hist.empty or "Volume" not in hist:
                    continue
                vol = hist["Volume"].iloc[-1]
            if not vol or vol <= 0:
                continue
            return float((vol / shares) * 100.0)
        except Exception:
            pass
    return None


def get_stage_sub_code(stage: int, bias65: float) -> str:
    if stage != 1:
        return ""
    if bias65 < 0.05:
        return "1-1"
    if bias65 <= 0.12:
        return "1-2"
    return "1-3"


def get_stage_sub(
    stage: int, bias65: float, above_cnt: int, now_p: float, ma260: float
) -> str:
    if stage == 1:
        if bias65 < 0.05:
            return "一之一（剛突破）"
        if bias65 <= 0.12:
            return "一之二（趨勢成形）"
        return "一之三（短線過熱）"
    if stage == 2:
        return (
            "二之一（多頭架構擴散）" if above_cnt < 8 else "二之二（全均線發散）"
        )
    if stage == 3:
        return "三之一（高檔乖離過大）" if bias65 > 0.10 else "三之二（頭部背離確認）"
    return "四之一（有效破線）" if now_p < ma260 else "四之二（區間弱勢整理）"


def classify_stage(
    now_p, ma_now, above_cnt, yoy_v, eps_v, eps_g, pe_v, pe_chg, p_chg
):
    ma65 = ma_now[65]
    ma260 = ma_now[260]
    bias65 = (now_p / ma65 - 1) if ma65 > 0 else 0.0
    ma_bull = (above_cnt >= 7) and (ma65 >= ma260)

    eps_up = (
        (eps_v is not None)
        and (eps_v > 0)
        and (eps_g is not None)
        and (eps_g >= 0.15)
    )
    rev_surge = (yoy_v is not None) and (yoy_v >= 0.25)

    if (eps_v is not None and eps_v < 0) or (
        not eps_up and (rev_surge or p_chg >= 0.45) and above_cnt >= 5
    ):
        stage, base_label, reason = (
            1,
            "初升段（題材/估值先行）",
            "營收或價格先動，獲利尚未全面兌現。",
        )
    elif eps_up and (pe_chg is None or pe_chg >= -0.15):
        stage, base_label, reason = (
            2,
            "主升段（雙引擎）",
            "獲利動能與估值同步向上。",
        )
    elif ma_bull and (rev_surge or (eps_v is not None and eps_v > 0)):
        stage, base_label, reason = (
            2,
            "主升段（均線/營收共振）",
            "站穩多數均線且基本面維持擴張。",
        )
    elif eps_up and pe_chg is not None and pe_chg < -0.15:
        stage, base_label, reason = (
            3,
            "末升段（估值壓縮）",
            "獲利仍在高檔，但本益比開始修正。",
        )
    elif above_cnt <= 3 or (now_p < ma260 and bias65 < -0.05):
        stage, base_label, reason = (
            4,
            "空頭／整理觀察",
            "均線結構偏弱，先看止跌與量縮打底。",
        )
    else:
        stage = 1 if bias65 >= 0.15 else 4
        base_label = "待核對（財報缺漏防呆）"
        reason = "部分季報/PE 缺漏，避免直接塞入空頭。"

    sub = get_stage_sub(stage, bias65, above_cnt, now_p, ma260)
    return stage, f"{base_label} · {sub}", reason


def screen_stage1_both_markets(
    max_workers: int = 4,
    min_bias65: float = -10.0,
    max_bias65: float = 30.0,
    enable_bias65_filter: bool = True,
    enable_high_heat_filter: bool = False,
    min_high_heat_pct: float = 5.0,
    enable_turnover_filter: bool = False,
    min_turnover_pct: float = 3.0,
    enable_capital_flow_filter: bool = False,
    min_inflow_ratio_pct: float = 55.0,
    enable_volume_filter: bool = False,
    min_volume_ratio: float = 1.5,
    volume_ma_window: int = 20,
    include_etf: bool = False,
    progress_cb=None,
) -> tuple[pd.DataFrame, dict[str, int]]:
    pool = load_all_tw_stocks(include_etf=include_etf)
    codes = list(pool.keys())
    counts = {
        "上市總數": sum(1 for c, v in pool.items() if v["market"] == "TWSE"),
        "上櫃總數": sum(1 for c, v in pool.items() if v["market"] == "TPEX"),
        "Stage1上市": 0,
        "Stage1上櫃": 0,
    }
    total = len(codes)
    if total == 0:
        return pd.DataFrame(), counts

    results = []
    done = 0
    start_fetch = (pd.Timestamp.today() - pd.Timedelta(days=840)).strftime(
        "%Y-%m-%d"
    )

    def _worker(code: str):
        try:
            meta = pool[code]
            close_full, src = load_price(code, start_fetch, meta["suffix"])
            if close_full is None or len(close_full) < 80:
                return None
            ma_full = {
                p: close_full.rolling(p, min_periods=1).mean()
                for p in MA_PERIODS
            }
            now_p = float(close_full.iloc[-1])
            ma_now = {p: float(ma_full[p].iloc[-1]) for p in MA_PERIODS}
            above_cnt = sum(1 for p in MA_PERIODS if now_p >= ma_now[p])
            win = close_full.tail(min(len(close_full), 250))
            p_chg = (
                float(win.iloc[-1] / win.iloc[0] - 1)
                if float(win.iloc[0]) > 0
                else 0.0
            )

            yoy_v = None
            rev = fm_get(code, "TaiwanStockMonthRevenue", start_fetch)
            if not rev.empty and {
                "revenue_year",
                "revenue_month",
                "revenue",
            } <= set(rev.columns):
                rev = rev.copy()
                for col in ("revenue_year", "revenue_month", "revenue"):
                    rev[col] = pd.to_numeric(rev[col], errors="coerce")
                rev = rev.dropna().sort_values(
                    ["revenue_year", "revenue_month"]
                )
                if not rev.empty:
                    last_r = rev.iloc[-1]
                    yr, mo = int(last_r["revenue_year"]), int(
                        last_r["revenue_month"]
                    )
                    prev = rev[
                        (rev["revenue_year"] == yr - 1)
                        & (rev["revenue_month"] == mo)
                    ]
                    if not prev.empty and float(prev.iloc[-1]["revenue"]) > 0:
                        yoy_v = (
                            float(last_r["revenue"])
                            / float(prev.iloc[-1]["revenue"])
                            - 1
                        )

            eps_v, eps_g = None, None
            fin = fm_get(
                code, "TaiwanStockFinancialStatements", start_fetch
            )
            if not fin.empty and {"date", "type", "value"} <= set(
                fin.columns
            ):
                tbl = fin.sort_values("date").pivot_table(
                    index="date",
                    columns="type",
                    values="value",
                    aggfunc="last",
                )
                if "EPS" in tbl.columns:
                    eps_t4 = (
                        pd.to_numeric(tbl["EPS"], errors="coerce")
                        .dropna()
                        .rolling(4)
                        .sum()
                        .dropna()
                    )
                    if not eps_t4.empty:
                        eps_v = float(eps_t4.iloc[-1])
                    if len(eps_t4) >= 5 and eps_t4.iloc[-5] > 0:
                        eps_g = float(eps_t4.iloc[-1] / eps_t4.iloc[-5] - 1)

            pe_v, pe_chg = None, None
            per = fm_get(code, "TaiwanStockPER", start_fetch)
            if not per.empty and {"date", "PER"} <= set(per.columns):
                pe_s = pd.to_numeric(
                    per.groupby(per["date"].astype(str).str[:7])[
                        "PER"
                    ].last(),
                    errors="coerce",
                ).dropna()
                pe_s = pe_s[pe_s > 0]
                if not pe_s.empty:
                    pe_v = float(pe_s.iloc[-1])
                if len(pe_s) >= 7 and pe_s.iloc[-7] > 0:
                    pe_chg = float(pe_s.iloc[-1] / pe_s.iloc[-7] - 1)

            stage, label, _ = classify_stage(
                now_p, ma_now, above_cnt, yoy_v, eps_v, eps_g, pe_v, pe_chg, p_chg
            )
            bias65 = (now_p / ma_now[65] - 1) if ma_now[65] > 0 else 0.0
            bias_pct = bias65 * 100

            if enable_bias65_filter and not (
                min_bias65 <= bias_pct <= max_bias65
            ):
                return None
            if stage != 1:
                return None

            chg_1d = (
                float((now_p - close_full.iloc[-2]) / close_full.iloc[-2] * 100)
                if len(close_full) >= 2 and close_full.iloc[-2] > 0
                else 0.0
            )
            chg_5d = (
                float((now_p - close_full.iloc[-6]) / close_full.iloc[-6] * 100)
                if len(close_full) >= 6 and close_full.iloc[-6] > 0
                else 0.0
            )

            is_high_heat = (chg_1d >= min_high_heat_pct) or (
                chg_5d >= min_high_heat_pct * 2
            )
            if enable_high_heat_filter and not is_high_heat:
                return None

            turnover_rate = load_realtime_turnover_rate(
                code, meta["suffix"]
            )
            is_high_turnover = (
                turnover_rate is not None
                and turnover_rate >= min_turnover_pct
            )
            if enable_turnover_filter and not is_high_turnover:
                return None

            net_inflow, inflow_ratio = load_realtime_capital_flow(
                code, meta["suffix"]
            )
            is_cf_pass = (
                inflow_ratio is not None and inflow_ratio >= min_inflow_ratio_pct
            )
            if enable_capital_flow_filter and not is_cf_pass:
                return None

            vol_ratio = load_realtime_volume_ratio(
                code, meta["suffix"], ma_window=volume_ma_window
            )
            is_vol_pass = vol_ratio is not None and vol_ratio >= min_volume_ratio
            if enable_volume_filter and not is_vol_pass:
                return None

            if inflow_ratio is None:
                cf_str = "—"
            elif inflow_ratio >= 55.0:
                cf_str = "💰 資金流入"
            elif inflow_ratio < 45.0:
                cf_str = "淨流出"
            else:
                cf_str = "中性"

            return {
                "代號": code,
                "名稱": meta["name"],
                "市場": meta["market_zh"],
                "細分": get_stage_sub_code(stage, bias65),
                "子階段": label,
                "現價": round(now_p, 2),
                "MA站數": f"{above_cnt}/8",
                "65MA乖離%": round(bias_pct, 1),
                "1日漲幅%": round(chg_1d, 1),
                "5日漲幅%": round(chg_5d, 1),
                "動能狀態": "🔥 高熱度" if is_high_heat else "一般",
                "即時週轉率%": (
                    round(turnover_rate, 2)
                    if turnover_rate is not None
                    else None
                ),
                "週轉強度": "⚡ 高週轉" if is_high_turnover else "一般",
                "淨流入(百萬)": (
                    round(net_inflow, 1) if net_inflow is not None else None
                ),
                "買盤力道%": (
                    round(inflow_ratio, 1) if inflow_ratio is not None else None
                ),
                "資金流向": cf_str,
                "量比": round(vol_ratio, 2) if vol_ratio is not None else None,
                "量能狀態": (
                    "🚀 爆量突破" if is_vol_pass else ("一般" if vol_ratio else "—")
                ),
                "營收YoY%": None if yoy_v is None else round(yoy_v * 100, 1),
                "EPS_T4": None if eps_v is None else round(eps_v, 2),
                "PE": None if pe_v is None else round(pe_v, 1),
                "來源": src,
            }
        except Exception:
            return None

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = {ex.submit(_worker, c): c for c in codes}
        for fut in as_completed(futures):
            done += 1
            if progress_cb and (done % 15 == 0 or done == total):
                progress_cb(done, total)
            try:
                row = fut.result()
            except Exception:
                row = None
            if not row:
                continue
            results.append(row)
            if row["市場"] == "上市":
                counts["Stage1上市"] += 1
            else:
                counts["Stage1上櫃"] += 1

    if not results:
        return pd.DataFrame(), counts
    df = (
        pd.DataFrame(results)
        .sort_values(["65MA乖離%", "代號"], ascending=[True, True])
        .reset_index(drop=True)
    )
    return df, counts


# --- UI 與主畫面配置 ---
full_pool = load_all_tw_stocks(include_etf=True)
if "search_query" not in st.session_state:
    st.session_state["search_query"] = "7767"

with st.sidebar:
    st.caption("篩選開關已同步顯示在下方「上市＋上櫃即時篩選 Stage 1」主畫面。")
    st.write("若想調整預設數值，也可在主畫面展開區直接勾選與修改。")

c1, c2, c3, c4, c5 = st.columns([2.2, 1.1, 1.4, 1.4, 1.1])
raw_query = c1.text_input(
    "股票代號或名稱（輸入後按 Enter 立刻出圖）", key="search_query"
)
custom_start = c2.text_input("起始日", value="")

code = resolve_query_to_code(raw_query, full_pool)
hint = META_HINTS.get(code, {})

if st.session_state.get("last_code") != code:
    st.session_state["last_code"] = code
    st.session_state["pos_x"] = 2.60

pos_x = c3.slider("階段內位置", 0.95, 3.20, step=0.05, key="pos_x")
ma_mode = c4.selectbox("均線 (MA)", ["全部 8 條", "65 / 260", "不顯示"], index=0)
show_factors = c5.checkbox("EPS/PE線", value=True)

plot_ma_periods = (
    MA_PERIODS
    if ma_mode == "全部 8 條"
    else ([65, 260] if ma_mode == "65 / 260" else [])
)

start_dt = custom_start.strip() or hint.get("start", "2024-06-01")
fetch_dt = (pd.to_datetime(start_dt) - pd.DateOffset(months=36)).strftime(
    "%Y-%m-%d"
)

with st.spinner(f"載入 {code} 中..."):
    pref_suffix = full_pool.get(code, {}).get("suffix", "")
    close_full, src = load_price(code, fetch_dt, pref_suffix)
    name, en_tag = resolve_stock_name(code, src, full_pool)
    header_main = f"{code} {name}" if name != code else code
    badge_txt = header_main

    ma_full = {
        p: close_full.rolling(p, min_periods=1).mean() for p in MA_PERIODS
    }
    close = close_full[
        close_full.index >= pd.to_datetime(start_dt).normalize()
    ]
    if len(close) < 2:
        close = close_full
    ma_series = {
        p: ma_full[p].reindex(close.index).ffill() for p in MA_PERIODS
    }

    now_p = float(close.iloc[-1])
    ma_now = {p: float(ma_series[p].iloc[-1]) for p in MA_PERIODS}
    above_cnt = sum(1 for p in MA_PERIODS if now_p >= ma_now[p])
    as_of = close.index[-1].strftime("%m/%d")
    p_chg = float(close.iloc[-1] / close.iloc[0] - 1)

    yoy_txt, yoy_v = "營收年增 --", None
    rev = fm_get(code, "TaiwanStockMonthRevenue", fetch_dt)
    if not rev.empty and {
        "revenue_year",
        "revenue_month",
        "revenue",
    } <= set(rev.columns):
        rev = rev.copy()
        for col in ("revenue_year", "revenue_month", "revenue"):
            rev[col] = pd.to_numeric(rev[col], errors="coerce")
        rev = rev.dropna().sort_values(["revenue_year", "revenue_month"])
        if not rev.empty:
            last_r = rev.iloc[-1]
            yr, mo = int(last_r["revenue_year"]), int(last_r["revenue_month"])
            prev = rev[
                (rev["revenue_year"] == yr - 1) & (rev["revenue_month"] == mo)
            ]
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
                / pd.to_numeric(tbl["Revenue"], errors="coerce").replace(
                    0, np.nan
                )
                * 100
            ).dropna().tail(3)
            if len(gm) >= 2:
                arrow = "▲" if gm.iloc[-1] >= gm.iloc[-2] else "▼"
                margin_txt = (
                    "毛利率 "
                    + "→".join(f"{x:.1f}" for x in gm.values)
                    + f"% {arrow}"
                )
        if "EPS" in tbl.columns:
            eps_q = pd.to_numeric(tbl["EPS"], errors="coerce").dropna()
            eps_t4 = eps_q.rolling(4).sum().dropna()
            if not eps_t4.empty:
                eps_v = float(eps_t4.iloc[-1])
                eps_txt = f"近四季 EPS {eps_v:.1f} 元"
            if len(eps_t4) >= 5 and eps_t4.iloc[-5] > 0:
                eps_g = float(eps_t4.iloc[-1] / eps_t4.iloc[-5] - 1)
        for k in (
            "CashFlowsFromOperatingActivities",
            "OperatingCashFlow",
        ):
            if k in tbl.columns:
                ocf = pd.to_numeric(tbl[k], errors="coerce").dropna()
                if not ocf.empty:
                    ocf_txt = (
                        f"前季營業現金 {float(ocf.iloc[-1]) / 1e8:+.1f} 億"
                    )
                break

    pe_v, pe_chg, pe_txt = None, None, "本益比 --"
    per = fm_get(code, "TaiwanStockPER", fetch_dt)
    if not per.empty and {"date", "PER"} <= set(per.columns):
        pe_s = (
            pd.to_numeric(
                per.groupby(per["date"].astype(str).str[:7])["PER"].last(),
                errors="coerce",
            )
            .dropna()
        )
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

fig.text(
    0.03,
    0.946,
    header_main,
    color="#facc15",
    fontsize=31,
    fontweight="bold",
    fontproperties=fp,
)
fig.text(
    0.03,
    0.916,
    f"{en_tag}  ｜  （線+財+數據）",
    color="#cbd5e1",
    fontsize=15.5,
    fontproperties=fp,
)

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
fig.text(
    0.965,
    0.950,
    f"MA {above_cnt}/8 [{src}]",
    color="#94a3b8",
    fontsize=12.5,
    ha="right",
    fontproperties=fp,
)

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
    (
        "② 主升段",
        "供給小量增加，\nEPS開始增長，\n本益比維持在高檔往上推",
        "#f43f5e",
    ),
    ("③ 末升段", "供給大量出爐，\nEPS跳升，\n本益比下滑", "#3b82f6"),
    (
        "④ 空頭",
        "供需已經平衡，\n獲利持平或下滑，\n本益比繼續下滑",
        "#a855f7",
    ),
]
for i, (title, desc, col) in enumerate(stage_defs):
    ax.axvspan(i, i + 1, color=col, alpha=0.22 if i + 1 == stage else 0.09)
    if i:
        ax.axvline(i, color="#1e293b", lw=1.2)
    ax.text(
        i + 0.03,
        0.99,
        title,
        color="white",
        fontsize=19.5,
        fontweight="bold",
        va="top",
        fontproperties=fp,
    )
    ax.text(
        i + 0.03,
        0.87,
        desc,
        color="#e2e8f0",
        fontsize=13.5,
        va="top",
        linespacing=1.35,
        fontproperties=fp,
    )

stage_left, stage_right = float(stage - 1), float(stage)
ratio_x = float(np.clip((pos_x - 0.95) / (3.20 - 0.95), 0.0, 1.0))
cur_x = stage_left + 0.14 + 0.56 * ratio_x

c_vals = close.values.astype(float)
sm = (
    pd.Series(c_vals)
    .ffill()
    .bfill()
    .rolling(5, min_periods=1, center=True)
    .mean()
    .values
)
lo, hi = np.quantile(sm, 0.01), np.quantile(sm, 0.99)
span = hi - lo if hi != lo else 1.0
x_c = np.linspace(max(0.03, stage_left - 0.85), cur_x, len(c_vals))
y_c = 0.25 + 0.42 * np.clip((sm - lo) / span, 0, 1)

for p in plot_ma_periods:
    m_vals = ma_series[p].values.astype(float)
    y_m = 0.25 + 0.42 * np.clip((m_vals - lo) / span, 0, 1)
    ax.plot(
        x_c,
        y_m,
        color=MA_COLORS[p],
        lw=1.8 if p in (65, 260) else 1.15,
        alpha=0.92,
        zorder=3,
    )
ax.plot(x_c, y_c, color="#facc15", lw=2.5, zorder=5)

EPS_COL, PE_COL = "#e879f9", "#38bdf8"
eps_y, pe_y = 0.085, 0.160
if show_factors:
    t_lin = np.linspace(0, 1, len(c_vals))
    eps_curve = 0.075 + 0.045 * np.sin(t_lin * np.pi * 0.9) + 0.015 * t_lin
    pe_curve = 0.155 + 0.045 * np.sin(t_lin * np.pi * 1.1) + 0.015 * (1 - t_lin)
    ax.plot(x_c, eps_curve, color=EPS_COL, lw=1.7, ls="-.", alpha=0.90, zorder=4)
    ax.plot(x_c, pe_curve, color=PE_COL, lw=1.8, ls=":", alpha=0.92, zorder=4)
    eps_y, pe_y = float(eps_curve[-1]), float(pe_curve[-1])

hi_i = int(np.argmax(sm))
ax.scatter([x_c[hi_i]], [y_c[hi_i]], color="#f43f5e", s=55, zorder=6)
ax.text(
    x_c[hi_i],
    min(0.76, y_c[hi_i] + 0.08),
    f"最高 {sm[hi_i]:.1f}\n▼",
    color="#fb7185",
    fontsize=12,
    fontweight="bold",
    ha="center",
    fontproperties=fp,
)

y_now = float(y_c[-1])
ax.axvline(cur_x, ymin=0.05, ymax=0.75, color="#e2e8f0", ls=":", lw=1.6)
ax.scatter(
    [cur_x],
    [y_now],
    s=120,
    facecolor="#facc15",
    edgecolor="white",
    lw=2,
    zorder=7,
)
ax.text(
    cur_x,
    0.77,
    "現在位置",
    color="#070b14",
    fontsize=12.5,
    fontweight="bold",
    ha="center",
    fontproperties=fp,
    bbox=dict(
        boxstyle="square,pad=0.24", facecolor="white", edgecolor="none"
    ),
)
ax.text(
    cur_x - 0.02,
    y_now + 0.04,
    f"現在 {now_p:.0f}",
    color="white",
    fontsize=13,
    fontweight="bold",
    ha="right",
    fontproperties=fp,
)

if eps_v is not None:
    ax.scatter([cur_x], [eps_y], color=EPS_COL, s=55, zorder=6)
    ax.text(
        cur_x + 0.02,
        eps_y,
        f"EPS {eps_v:.1f} 元（粉線）",
        color="#f0abfc",
        fontsize=11.5,
        fontweight="bold",
        va="center",
        fontproperties=fp,
    )
if pe_v is not None:
    ax.scatter([cur_x], [pe_y], color=PE_COL, s=55, zorder=6)
    ax.text(
        cur_x + 0.02,
        pe_y,
        f"PE {pe_v:.1f} 倍（藍線）",
        color="#7dd3fc",
        fontsize=11.5,
        fontweight="bold",
        va="center",
        fontproperties=fp,
    )

b_px = max(now_p * 1.15, ma_now[65] * 1.35)
a_px = now_p
c_px = min(now_p * 0.88, max(ma_now[65], now_p * 0.80))
if c_px >= a_px:
    c_px = a_px * 0.90
b_pct, c_pct = (b_px / now_p - 1) * 100, (c_px / now_p - 1) * 100
x_fut = np.linspace(cur_x, min(stage_right - 0.06, cur_x + 0.28), 25)
yb = float(np.clip(y_now + b_pct / 100 * 0.45, 0.46, 0.72))
yc = float(np.clip(y_now + c_pct / 100 * 0.45, 0.20, 0.42))
ax.plot(x_fut, np.linspace(y_now, yb, len(x_fut)), color="#f43f5e", lw=2.4, zorder=8)
ax.plot(
    x_fut,
    np.linspace(y_now, y_now, len(x_fut)),
    color="#e2e8f0",
    lw=1.9,
    ls="--",
    zorder=8,
)
ax.plot(
    x_fut,
    np.linspace(y_now, yc, len(x_fut)),
    color="#22c55e",
    lw=2.4,
    ls="--",
    zorder=8,
)

tx = min(stage_right - 0.02, x_fut[-1] + 0.02)
for y_t, txt, fg_c, bg_c in [
    (yb, f"B {b_px:.0f} ▲{abs(b_pct):.0f}%", "white", "#9f1239"),
    (y_now, f"A {a_px:.0f} 持平", "#f8fafc", "#334155"),
    (yc, f"C {c_px:.0f} ▼{abs(c_pct):.0f}%", "#bbf7d0", "#14532d"),
]:
    ax.text(
        tx,
        y_t,
        txt,
        color=fg_c,
        fontsize=11.5,
        fontweight="bold",
        ha="left",
        va="center",
        fontproperties=fp,
        bbox=dict(
            boxstyle="round,pad=0.22", facecolor=bg_c, edgecolor="none"
        ),
    )

ax.set_xticks([0.05, 1.05, 2.05, 3.05])
ax.set_xticklabels(
    [
        close.index[0].strftime("%Y/%m"),
        "",
        "",
        close.index[-1].strftime("%Y/%m"),
    ],
    color="#94a3b8",
    fontsize=11.5,
)

bar_l = fig.add_axes([0.23, 0.370, 0.24, 0.034], facecolor="#e11d48")
bar_r = fig.add_axes([0.54, 0.370, 0.24, 0.034], facecolor="#6366f1")
for b_ax, txt in [(bar_l, "超額報酬"), (bar_r, "出貨量增")]:
    b_ax.set_xticks([])
    b_ax.set_yticks([])
    for sp in b_ax.spines.values():
        sp.set_visible(False)
    b_ax.text(
        0.5,
        0.5,
        txt,
        color="white",
        fontsize=14,
        fontweight="bold",
        ha="center",
        va="center",
        fontproperties=fp,
    )
fig.text(
    0.51,
    0.346,
    hint.get("seg_note", "經營項目各在哪一段（依代號補充）"),
    color="#94a3b8",
    fontsize=11.5,
    ha="center",
    fontproperties=fp,
)

segments = hint.get(
    "segments",
    [
        ("主力業務 1", "待填入"),
        ("主力業務 2", "待填入"),
        ("主力業務 3", "待填入"),
        ("其他業務", "待填入"),
    ],
)
for i, (s_title, s_sub) in enumerate(segments[:4]):
    box = fig.add_axes([0.03 + i * 0.235, 0.272, 0.228, 0.068], facecolor="#0f172a")
    box.set_xticks([])
    box.set_yticks([])
    for sp in box.spines.values():
        sp.set_color("#1e293b")
    box.text(
        0.04,
        0.68,
        s_title,
        color="#38bdf8" if i == 0 else "#f8fafc",
        fontsize=13,
        fontweight="bold",
        va="center",
        fontproperties=fp,
    )
    box.text(
        0.04,
        0.28,
        s_sub,
        color="#94a3b8",
        fontsize=11.5,
        va="center",
        fontproperties=fp,
    )

sum_box = fig.add_axes([0.03, 0.182, 0.935, 0.080], facecolor="#0b1220")
sum_box.set_xticks([])
sum_box.set_yticks([])
for sp in sum_box.spines.values():
    sp.set_color("#1e293b")
sum_box.text(
    0.015,
    0.68,
    badge_txt,
    color="white",
    fontsize=14.5,
    fontweight="bold",
    va="center",
    fontproperties=fp,
)
sum_box.text(
    0.015,
    0.28,
    f"股價 {now_p:.0f} 元 ({as_of})｜MA {above_cnt}/8",
    color="#94a3b8",
    fontsize=11.5,
    va="center",
    fontproperties=fp,
)
sum_box.text(
    0.24,
    0.68,
    yoy_txt,
    color="#e2e8f0",
    fontsize=13,
    fontweight="bold",
    va="center",
    fontproperties=fp,
)
sum_box.text(
    0.24,
    0.28,
    pe_txt,
    color="#7dd3fc",
    fontsize=12,
    va="center",
    fontproperties=fp,
)
sum_box.text(
    0.43,
    0.68,
    margin_txt,
    color="#e2e8f0",
    fontsize=13,
    fontweight="bold",
    va="center",
    fontproperties=fp,
)
sum_box.text(
    0.43,
    0.28,
    ocf_txt,
    color="#cbd5e1",
    fontsize=12,
    va="center",
    fontproperties=fp,
)
sum_box.text(
    0.70,
    0.68,
    eps_txt,
    color="#f0abfc",
    fontsize=13,
    fontweight="bold",
    va="center",
    fontproperties=fp,
)
sum_box.text(
    0.70,
    0.28,
    f"65MA {ma_now[65]:.1f} / 260MA {ma_now[260]:.1f}",
    color="#94a3b8",
    fontsize=11.5,
    va="center",
    fontproperties=fp,
)

bias65_pct = (
    (now_p / ma_now[65] - 1) * 100 if ma_now[65] > 0 else 0.0
)
thesis = (
    (f"位置：{stage_label}", stage_reason),
    ("還缺：乖離與財報驗證", f"距 65MA {bias65_pct:+.0f}%，留意回測"),
    ("看點：風控與量能", f"參考支撐 {c_px:.0f} / 壓力 {b_px:.0f}"),
)
for i, ((th, tb), col) in enumerate(
    zip(thesis, ["#2dd4bf", "#f43f5e", "#facc15"])
):
    tbox = fig.add_axes([0.03 + i * 0.315, 0.042, 0.305, 0.122], facecolor="#0f172a")
    tbox.set_xticks([])
    tbox.set_yticks([])
    for sp in tbox.spines.values():
        sp.set_visible(False)
    tbox.axvline(0.012, color=col, lw=4.5)
    tbox.text(
        0.04,
        0.70,
        th,
        color=col,
        fontsize=15,
        fontweight="bold",
        va="center",
        fontproperties=fp,
    )
    tbox.text(
        0.04,
        0.30,
        tb,
        color="#cbd5e1",
        fontsize=12.8,
        va="center",
        fontproperties=fp,
    )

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
    for p in plot_ma_periods:
        ax_z.plot(
            x_idx,
            ma_series[p].values.astype(float),
            color=MA_COLORS[p],
            lw=2.0 if p in (65, 260) else 1.35,
            alpha=0.92,
            label=f"{p}MA",
        )
    ax_z.plot(
        x_idx, close.values.astype(float), color="#facc15", lw=2.5, zorder=5, label="股價"
    )
    ax_z.scatter(
        [len(close) - 1], [now_p], color="#facc15", edgecolor="white", s=95, zorder=6
    )
    tick_pos = np.linspace(0, len(close) - 1, 6, dtype=int)
    ax_z.set_xticks(tick_pos)
    ax_z.set_xticklabels(
        [close.index[i].strftime("%y/%m/%d") for i in tick_pos],
        color="#94a3b8",
        fontsize=11.5,
    )
    ax_z.tick_params(axis="y", colors="#94a3b8", labelsize=11.5)
    ax_z.grid(True, alpha=0.18, color="#475569")
    for sp in ["top", "right"]:
        ax_z.spines[sp].set_visible(False)
    for sp in ["left", "bottom"]:
        ax_z.spines[sp].set_color("#334155")
    leg = ax_z.legend(
        loc="upper left",
        bbox_to_anchor=(1.01, 1.0),
        fontsize=11.5,
        facecolor="#0f172a",
        edgecolor="#334155",
    )
    for txt in leg.get_texts():
        txt.set_color("#e2e8f0")
        if fp is not None:
            txt.set_fontproperties(fp)
    st.pyplot(
        fig_z,
        use_container_width=True,
        clear_figure=True,
        bbox_inches="tight",
    )

# --- 上市＋上櫃即時 Stage 1 篩選（含 1-1 / 1-2 / 1-3 分類） ---
st.divider()
with st.expander(
    "🌐 上市＋上櫃即時篩選 Stage 1（只留 Stage 1）", expanded=True
):
    c_a, c_b = st.columns([1, 1])
    inc_etf = c_a.checkbox("包含 ETF (00xxx)", value=False)
    workers = c_b.slider("併發數", 1, 8, 4)

    st.markdown("**篩選條件勾選（主畫面直接切換）**")
    f1, f2 = st.columns(2)
    use_bias65_filter = f1.checkbox("✅ 65MA 乖離率過濾", value=True)
    use_high_heat_filter = f2.checkbox("✅ 高熱度動能", value=False)
    use_turnover_filter = f1.checkbox("✅ 即時週轉率", value=False)
    use_capital_flow_filter = f2.checkbox("✅ 即時資金流", value=False)
    use_volume_filter = f1.checkbox("✅ 量能爆量突破", value=False)

    with st.expander("調整篩選門檻數值", expanded=False):
        bias_min, bias_max = st.slider(
            "65MA 乖離% 區間",
            -30.0,
            50.0,
            (-10.0, 30.0),
            disabled=not use_bias65_filter,
        )
        min_high_heat_ui = st.number_input(
            "高熱度單日漲幅門檻 (%)",
            0.0,
            50.0,
            5.0,
            disabled=not use_high_heat_filter,
        )
        min_turnover_ui = st.number_input(
            "即時週轉率門檻 (%)",
            0.0,
            100.0,
            3.0,
            disabled=not use_turnover_filter,
        )
        min_inflow_ratio_ui = st.number_input(
            "買盤力道門檻 (%)",
            0.0,
            100.0,
            55.0,
            disabled=not use_capital_flow_filter,
        )
        min_volume_ratio_ui = st.number_input(
            "量比門檻 (相對於均量)",
            0.1,
            20.0,
            1.5,
            disabled=not use_volume_filter,
        )
        volume_ma_window_ui = st.number_input(
            "均量週期 (日)",
            1,
            60,
            20,
            disabled=not use_volume_filter,
        )

    if st.button("開始即時掃描上市＋上櫃 Stage 1"):
        prog = st.progress(0.0, text="準備載入上市＋上櫃清單...")

        def _upd(d, t):
            prog.progress(min(d / t, 1.0), text=f"掃描進度：{d} / {t}")

        df_s1, stats = screen_stage1_both_markets(
            max_workers=workers,
            min_bias65=bias_min,
            max_bias65=bias_max,
            enable_bias65_filter=use_bias65_filter,
            enable_high_heat_filter=use_high_heat_filter,
            min_high_heat_pct=min_high_heat_ui,
            enable_turnover_filter=use_turnover_filter,
            min_turnover_pct=min_turnover_ui,
            enable_capital_flow_filter=use_capital_flow_filter,
            min_inflow_ratio_pct=min_inflow_ratio_ui,
            enable_volume_filter=use_volume_filter,
            min_volume_ratio=min_volume_ratio_ui,
            volume_ma_window=int(volume_ma_window_ui),
            include_etf=inc_etf,
            progress_cb=_upd,
        )
        prog.empty()
        st.session_state["stage1_df"] = df_s1
        st.session_state["stage1_stats"] = stats

    df_s1 = st.session_state.get("stage1_df")
    stats = st.session_state.get("stage1_stats")
    if stats:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("上市掃描數", stats["上市總數"])
        m2.metric("上櫃掃描數", stats["上櫃總數"])
        m3.metric("Stage 1 上市", stats["Stage1上市"])
        m4.metric("Stage 1 上櫃", stats["Stage1上櫃"])

    if isinstance(df_s1, pd.DataFrame) and not df_s1.empty:
        f_col1, f_col2 = st.columns([1.5, 1.5])
        mkt_pick = f_col1.radio("市場篩選", ["全部", "上市", "上櫃"], horizontal=True)
        sub_pick = f_col2.radio("Stage 1 細分", ["全部", "1-1", "1-2", "1-3"], horizontal=True)

        view_df = df_s1.copy()
        if mkt_pick != "全部":
            view_df = view_df[view_df["市場"] == mkt_pick]
        if sub_pick != "全部":
            view_df = view_df[view_df["細分"] == sub_pick]

        st.dataframe(view_df, use_container_width=True)
        if not view_df.empty:
            options = [f"{r['代號']} {r['名稱']} ({r['市場']}·{r['細分']})" for _, r in view_df.iterrows()]
            picked = st.selectbox("選一檔帶入上方看圖", options)
            if st.button("帶入主圖"):
                chosen_code = picked.split(" ")[0]
                st.session_state["search_query"] = chosen_code
                st.session_state["last_code"] = ""
                st.rerun()
