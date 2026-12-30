from concurrent.futures import ThreadPoolExecutor, as_completed
import logging
import warnings

import matplotlib.pyplot as plt
import pandas as pd
import requests
import streamlit as st
import yfinance as yf

logging.getLogger("yfinance").setLevel(logging.CRITICAL)
warnings.filterwarnings("ignore")

st.set_page_config(page_title="即時 Stage 1 掃描", layout="wide")

MA_PERIODS = [13, 34, 55, 65, 144, 233, 260, 377]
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
        r = requests.get(
            "https://api.finmindtrade.com/api/v4/data", params=params, timeout=12
        )
        if not r.ok:
            return pd.DataFrame()
        payload = r.json()
        rows = payload.get("data") if isinstance(payload, dict) else []
        return pd.DataFrame(rows) if rows else pd.DataFrame()
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=86400, show_spinner=False)
def load_pool(
    include_etf: bool = False,
) -> tuple[dict[str, dict], str]:
    params = {"dataset": "TaiwanStockInfo"}
    if FINMIND_TOKEN:
        params["token"] = FINMIND_TOKEN
    status = "OK"
    rows = []
    try:
        r = requests.get(
            "https://api.finmindtrade.com/api/v4/data", params=params, timeout=25
        )
        if not r.ok:
            status = f"HTTP {r.status_code}"
        else:
            payload = r.json()
            if isinstance(payload, dict):
                rows = payload.get("data") or []
                if not rows:
                    status = f"空清單 ({payload.get('msg', 'no data')})"
            else:
                status = "非預期回傳格式"
    except Exception as e:
        status = f"例外: {e}"

    pool = {}
    for item in rows:
        if not isinstance(item, dict):
            continue
        sid = str(item.get("stock_id", "")).strip().upper()
        name = str(item.get("stock_name", "")).strip()
        raw_t = str(item.get("type", "")).strip().upper()
        if raw_t in ("TWSE", "上市"):
            mkt, sfx, mkt_zh = "TWSE", ".TW", "上市"
        elif raw_t in ("TPEX", "上櫃"):
            mkt, sfx, mkt_zh = "TPEX", ".TWO", "上櫃"
        else:
            continue
        if not sid or not name:
            continue
        is_4d = sid.isdigit() and len(sid) == 4 and not sid.startswith("00")
        is_etf = include_etf and sid.startswith("00")
        if is_4d or is_etf:
            pool[sid] = {
                "name": name,
                "market": mkt,
                "market_zh": mkt_zh,
                "suffix": sfx,
            }

    if not pool:
        for sid, name in CN.items():
            pool[sid] = {
                "name": name,
                "market": "TWSE",
                "market_zh": "上市",
                "suffix": ".TW",
            }
        return pool, f"退回備援清單 ({status})"
    return pool, f"完整清單 ({len(pool)} 檔)"
  @st.cache_data(ttl=600, show_spinner=False)
def load_close(code: str, start_dt: str, pref_sfx: str = ""):
    order = (
        [pref_sfx] if pref_sfx in (".TW", ".TWO") else []
    )
    for s in (".TW", ".TWO"):
        if s not in order:
            order.append(s)
    for sfx in order:
        try:
            df = yf.Ticker(code + sfx).history(
                start=start_dt, auto_adjust=True
            )
            if (
                isinstance(df, pd.DataFrame)
                and not df.empty
                and "Close" in df
            ):
                s = df["Close"].dropna()
                s.index = to_naive(s.index)
                s = s[~s.index.duplicated(keep="last")].sort_index()
                if len(s) >= 2:
                    return s, sfx
        except Exception:
            pass
    px = fm_get(code, "TaiwanStockPrice", start_dt)
    if not px.empty and {"date", "close"} <= set(px.columns):
        try:
            s = pd.Series(
                pd.to_numeric(px["close"], errors="coerce").values,
                index=to_naive(px["date"]),
            ).dropna()
            s = s[~s.index.duplicated(keep="last")].sort_index()
            if len(s) >= 2:
                return s, "FinMind"
        except Exception:
            pass
    return pd.Series(dtype=float), ""


def _safe_last_volume(ticker_obj, vols: pd.Series):
    last_v = vols.iloc[-1]
    try:
        fv = ticker_obj.fast_info.get("last_volume")
        if fv and fv > 0:
            return fv
    except Exception:
        pass
    return last_v


@st.cache_data(ttl=300, show_spinner=False)
def rt_flow(code: str, pref_sfx: str = ""):
    for sfx in (
        [pref_sfx] if pref_sfx in (".TW", ".TWO") else [".TW", ".TWO"]
    ):
        try:
            df = (
                yf.Ticker(code + sfx)
                .history(period="1d", interval="5m")
                .dropna()
            )
            if len(df) < 10:
                continue
            tp = (df["High"] + df["Low"] + df["Close"]) / 3.0
            inflow = tp >= tp.shift(1).bfill()
            mf = tp * df["Volume"]
            pos, neg = mf[inflow].sum(), mf[~inflow].sum()
            tot = pos + neg if (pos + neg) != 0 else 1e-6
            return float((pos - neg) / 1e6), float(pos / tot * 100.0)
        except Exception:
            pass
    return None, None


@st.cache_data(ttl=300, show_spinner=False)
def rt_vol_ratio(code: str, pref_sfx: str = "", win: int = 20):
    for sfx in (
        [pref_sfx] if pref_sfx in (".TW", ".TWO") else [".TW", ".TWO"]
    ):
        try:
            t = yf.Ticker(code + sfx)
            vols = t.history(period="3mo", interval="1d")["Volume"].dropna()
            if len(vols) <= win + 1:
                continue
            ma = vols.iloc[-(win + 1) : -1].mean()
            last_v = _safe_last_volume(t, vols)
            if ma > 0:
                return float(last_v / ma)
        except Exception:
            pass
    return None


@st.cache_data(ttl=300, show_spinner=False)
def rt_turnover(code: str, pref_sfx: str = ""):
    for sfx in (
        [pref_sfx] if pref_sfx in (".TW", ".TWO") else [".TW", ".TWO"]
    ):
        try:
            t = yf.Ticker(code + sfx)
            info = t.info or {}
            sh = info.get("sharesOutstanding") or info.get("floatShares")
            if not sh or sh <= 0:
                continue
            vols = t.history(period="5d", interval="1d")["Volume"].dropna()
            if vols.empty:
                continue
            vol = _safe_last_volume(t, vols)
            if vol and vol > 0:
                return float(vol / sh * 100.0)
        except Exception:
            pass
    return None


def sub_code(bias65: float) -> str:
    return "1-1" if bias65 < 0.05 else ("1-2" if bias65 <= 0.12 else "1-3")


def classify_stage_simple(
    now_p, ma65, ma260, above, yoy_v, eps_v, eps_g, pe_chg, p_chg
):
    bias65 = (now_p / ma65 - 1) if ma65 > 0 else 0.0
    eps_up = (
        (eps_v is not None)
        and (eps_v > 0)
        and (eps_g is not None)
        and (eps_g >= 0.15)
    )
    rev_surge = (yoy_v is not None) and (yoy_v >= 0.25)
    if (eps_v is not None and eps_v < 0) or (
        not eps_up and (rev_surge or p_chg >= 0.45) and above >= 5
    ):
        return 1, "初升段（題材/估值先行）"
    if eps_up and (pe_chg is None or pe_chg >= -0.15):
        return 2, "主升段（雙引擎）"
    if (
        above >= 7
        and ma65 >= ma260
        and (rev_surge or (eps_v is not None and eps_v > 0))
    ):
        return 2, "主升段（均線/營收共振）"
    if eps_up and pe_chg is not None and pe_chg < -0.15:
        return 3, "末升段（估值壓縮）"
    if above <= 3 or (now_p < ma260 and bias65 < -0.05):
        return 4, "空頭／整理觀察"
    return (1 if bias65 >= 0.15 else 4), "待核對（財報缺漏防呆）"


def screen_stage1(pool, workers, cfg, progress_cb=None):
    codes = list(pool.keys())
    stats = {
        "上市總數": sum(1 for v in pool.values() if v["market"] == "TWSE"),
        "上櫃總數": sum(1 for v in pool.values() if v["market"] == "TPEX"),
        "Stage1上市": 0,
        "Stage1上櫃": 0,
    }
    if not codes:
        return pd.DataFrame(), stats

    start_dt = (pd.Timestamp.today() - pd.Timedelta(days=840)).strftime(
        "%Y-%m-%d"
    )
    rows, done = [], 0

    def _job(code):
        meta = pool[code]
        s, src = load_close(code, start_dt, meta["suffix"])
        if s.empty or len(s) < 80:
            return None
        now_p = float(s.iloc[-1])
        ma65 = float(s.rolling(65, min_periods=1).mean().iloc[-1])
        ma260 = float(s.rolling(260, min_periods=1).mean().iloc[-1])
        above = sum(
            1
            for p in MA_PERIODS
            if now_p >= float(s.rolling(p, min_periods=1).mean().iloc[-1])
        )
        bias_pct = (now_p / ma65 - 1) * 100 if ma65 > 0 else 0.0

        win_s = s.tail(min(len(s), 250))
        p_chg = (
            float(win_s.iloc[-1] / win_s.iloc[0] - 1)
            if float(win_s.iloc[0]) > 0
            else 0.0
        )

        yoy_v = None
        rev = fm_get(code, "TaiwanStockMonthRevenue", start_dt)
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
            code, "TaiwanStockFinancialStatements", start_dt
        )
        if not fin.empty and {"date", "type", "value"} <= set(fin.columns):
            tbl = fin.sort_values("date").pivot_table(
                index="date", columns="type", values="value", aggfunc="last"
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

        pe_chg = None
        per = fm_get(code, "TaiwanStockPER", start_dt)
        if not per.empty and {"date", "PER"} <= set(per.columns):
            pe_s = pd.to_numeric(
                per.groupby(per["date"].astype(str).str[:7])[
                    "PER"
                ].last(),
                errors="coerce",
            ).dropna()
            pe_s = pe_s[pe_s > 0]
            if len(pe_s) >= 7 and pe_s.iloc[-7] > 0:
                pe_chg = float(pe_s.iloc[-1] / pe_s.iloc[-7] - 1)

        stage, label = classify_stage_simple(
            now_p, ma65, ma260, above, yoy_v, eps_v, eps_g, pe_chg, p_chg
        )
        if stage != 1:
            return None
        if cfg["use_bias65"] and not (
            cfg["bias_min"] <= bias_pct <= cfg["bias_max"]
        ):
            return None

        chg_1d = (
            float((now_p / s.iloc[-2] - 1) * 100)
            if len(s) >= 2 and s.iloc[-2] > 0
            else 0.0
        )
        chg_5d = (
            float((now_p / s.iloc[-6] - 1) * 100)
            if len(s) >= 6 and s.iloc[-6] > 0
            else 0.0
        )
        heat = (chg_1d >= cfg["heat_min"]) or (chg_5d >= cfg["heat_min"] * 2)
        if cfg["use_heat"] and not heat:
            return None

        turn = rt_turnover(code, meta["suffix"]) if cfg["use_turn"] else None
        if cfg["use_turn"] and (turn is None or turn < cfg["turn_min"]):
            return None

        _, ratio_mf = (
            rt_flow(code, meta["suffix"])
            if cfg["use_flow"]
            else (None, None)
        )
        if cfg["use_flow"] and (
            ratio_mf is None or ratio_mf < cfg["flow_min"]
        ):
            return None

        vr = (
            rt_vol_ratio(code, meta["suffix"], cfg["vol_win"])
            if cfg["use_vol"]
            else None
        )
        if cfg["use_vol"] and (vr is None or vr < cfg["vol_min"]):
            return None

        return {
            "代號": code,
            "名稱": meta["name"],
            "市場": meta["market_zh"],
            "細分": sub_code(bias_pct / 100),
            "子階段": label,
            "現價": round(now_p, 2),
            "MA站數": f"{above}/8",
            "65MA乖離%": round(bias_pct, 1),
            "1日%": round(chg_1d, 1),
            "5日%": round(chg_5d, 1),
            "週轉%": round(turn, 2) if turn is not None else None,
            "買盤%": round(ratio_mf, 1) if ratio_mf is not None else None,
            "量比": round(vr, 2) if vr is not None else None,
            "來源": src,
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
                stats[
                    "Stage1上市" if r["市場"] == "上市" else "Stage1上櫃"
                ] += 1

    if not rows:
        return pd.DataFrame(), stats
    return (
        pd.DataFrame(rows)
        .sort_values(["65MA乖離%", "代號"])
        .reset_index(drop=True),
        stats,
    )
  st.title("🌐 上市＋上櫃即時篩選 Stage 1")

c1, c2, c3 = st.columns([1.2, 1.2, 1.0])
inc_etf = c1.checkbox("包含 ETF", value=False)
workers = c2.slider("併發數", 1, 6, 3)
if c3.button("清快取重抓"):
    st.cache_data.clear()
    for k in ("s1_merged_df", "s1_stats", "done_batches"):
        st.session_state.pop(k, None)
    st.rerun()

pool, pool_status = load_pool(inc_etf)
total_pool = len(pool)
st.caption(f"清單來源：{pool_status}")
if "退回備援清單" in pool_status:
    st.warning(
        "目前未抓到完整上市＋上櫃清單；請確認 Secrets 的 FINMIND_TOKEN"
        " 或稍後再按「清快取重抓」。"
    )

f1, f2 = st.columns(2)
use_bias65 = f1.checkbox("勾選：65MA 乖離率", value=True)
use_heat = f2.checkbox("勾選：高熱度動能", value=False)
use_turn = f1.checkbox("勾選：即時週轉率", value=False)
use_flow = f2.checkbox("勾選：即時資金流", value=False)
use_vol = f2.checkbox("勾選：量能爆量突破", value=False)

with st.expander("門檻設定", expanded=False):
    bias_min, bias_max = st.slider(
        "65MA 乖離%",
        -30.0,
        50.0,
        (-10.0, 30.0),
        disabled=not use_bias65,
    )
    heat_min = st.number_input(
        "高熱度單日漲幅%", 0.0, 50.0, 5.0, disabled=not use_heat
    )
    turn_min = st.number_input(
        "週轉率門檻%", 0.0, 100.0, 3.0, disabled=not use_turn
    )
    flow_min = st.number_input(
        "買盤力道門檻%", 0.0, 100.0, 55.0, disabled=not use_flow
    )
    vol_min = st.number_input(
        "量比門檻", 0.1, 20.0, 1.5, disabled=not use_vol
    )
    vol_win = st.number_input("均量週期", 1, 60, 20, disabled=not use_vol)

c_s1, c_s2 = st.columns(2)
batch_size = c_s1.selectbox(
    "每批掃描檔數", [550, 300, 800, total_pool], index=0
)
start_idx = c_s2.number_input(
    "從第幾檔開始（0 為頭）",
    min_value=0,
    max_value=max(0, total_pool - 1),
    value=0,
    step=550,
)

pool_items = list(pool.items())
scan_pool = dict(
    pool_items[int(start_idx) : int(start_idx) + int(batch_size)]
)
st.caption(
    f"本批範圍：{int(start_idx)} ～ {int(start_idx) + len(scan_pool)} /"
    f" 共 {total_pool} 檔"
)

b1, b2 = st.columns(2)
run_batch = b1.button("掃描本批並合併")
clear_merged = b2.button("清空已合併結果")

if clear_merged:
    for k in ("s1_merged_df", "s1_stats", "done_batches"):
        st.session_state.pop(k, None)
    st.rerun()

if run_batch:
    prog = st.progress(0.0, text="本批掃描中...")
    df_batch, stats = screen_stage1(
        scan_pool,
        workers,
        {
            "use_bias65": use_bias65,
            "bias_min": bias_min,
            "bias_max": bias_max,
            "use_heat": use_heat,
            "heat_min": heat_min,
            "use_turn": use_turn,
            "turn_min": turn_min,
            "use_flow": use_flow,
            "flow_min": flow_min,
            "use_vol": use_vol,
            "vol_min": vol_min,
            "vol_win": int(vol_win),
        },
        lambda d, t: prog.progress(
            min(d / t, 1.0), text=f"本批進度：{d} / {t}"
        ),
    )
    prog.empty()

    prev_df = st.session_state.get("s1_merged_df")
    if isinstance(prev_df, pd.DataFrame) and not prev_df.empty:
        merged = (
            pd.concat([prev_df, df_batch], ignore_index=True)
            .drop_duplicates(subset=["代號"], keep="last")
        )
    else:
        merged = df_batch
    st.session_state["s1_merged_df"] = (
        merged.sort_values(["65MA乖離%", "代號"]).reset_index(drop=True)
        if not merged.empty
        else merged
    )
    st.session_state["s1_stats"] = stats

    done_batches = set(st.session_state.get("done_batches", []))
    done_batches.add(f"{int(start_idx)}-{int(start_idx) + len(scan_pool)}")
    st.session_state["done_batches"] = sorted(done_batches)

done_batches = st.session_state.get("done_batches", [])
if done_batches:
    st.caption("已完成批次：" + "、".join(done_batches))

stats = st.session_state.get("s1_stats")
if stats:
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("本批上市", stats["上市總數"])
    m2.metric("本批上櫃", stats["上櫃總數"])
    m3.metric("本批 Stage 1 上市", stats["Stage1上市"])
    m4.metric("本批 Stage 1 上櫃", stats["Stage1上櫃"])

merged_df = st.session_state.get("s1_merged_df")
if isinstance(merged_df, pd.DataFrame) and not merged_df.empty:
    c_m, c_s = st.columns(2)
    mkt_p = c_m.radio("市場", ["全部", "上市", "上櫃"], horizontal=True)
    sub_p = c_s.radio("細分", ["全部", "1-1", "1-2", "1-3"], horizontal=True)
    view = merged_df.copy()
    if mkt_p != "全部":
        view = view[view["市場"] == mkt_p]
    if sub_p != "全部":
        view = view[view["細分"] == sub_p]
    st.caption(
        f"目前已合併：{len(merged_df)} 檔（目前顯示 {len(view)} 檔）"
    )
    st.dataframe(view, use_container_width=True)
    st.download_button(
        "下載目前合併結果 CSV",
        merged_df.to_csv(index=False).encode("utf-8-sig"),
        file_name="stage1_merged.csv",
        mime="text/csv",
    )

    pick_code = st.text_input("看線圖代號", value="7767").strip()
    if pick_code:
        s_px, src = load_close(
            pick_code,
            (pd.Timestamp.today() - pd.Timedelta(days=600)).strftime(
                "%Y-%m-%d"
            ),
        )
        if not s_px.empty:
            fig, ax = plt.subplots(figsize=(12, 4))
            ax.plot(s_px.index, s_px.values, label="收盤價")
            ax.plot(
                s_px.index,
                s_px.rolling(65, min_periods=1).mean(),
                label="65MA",
            )
            ax.set_title(f"{pick_code} [{src}]")
            ax.legend()
            st.pyplot(fig, use_container_width=True, clear_figure=True)
