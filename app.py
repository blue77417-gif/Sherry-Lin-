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
def load_all_tw_stocks(include_etf: bool = False) -> tuple[dict[str, dict], str]:
    params = {"dataset": "TaiwanStockInfo"}
    if FINMIND_TOKEN:
        params["token"] = FINMIND_TOKEN
    status_msg = "OK"
    try:
        resp = requests.get(
            "https://api.finmindtrade.com/api/v4/data", params=params, timeout=25
        )
        if not resp.ok:
            status_msg = f"HTTP {resp.status_code}"
            rows = []
        else:
            payload = resp.json()
            rows = payload.get("data", []) if isinstance(payload, dict) else []
            if not rows:
                msg = payload.get("msg", "no data") if isinstance(payload, dict) else "no data"
                status_msg = f"空清單 ({msg})"
    except Exception as e:
        status_msg = f"例外: {e}"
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
    pool: dict[str, dict],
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
    progress_cb=None,
) -> tuple[pd.DataFrame, dict[str, int]]:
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
