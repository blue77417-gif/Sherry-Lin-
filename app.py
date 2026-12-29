import streamlit as st
import yfinance as yf
import pandas as pd
import matplotlib.pyplot as plt

st.set_page_config(page_title="8 階段均線分析", layout="wide")
st.title("8 階段均線分析")

symbol = st.text_input("輸入股票代號（例：2330.TW、AAPL、^TWII）", value="2330.TW")
period = st.selectbox("資料期間", ["6mo", "1y", "2y", "5y"], index=1)

if symbol:
    df = yf.download(symbol, period=period, progress=False)
    if df.empty:
        st.error("抓不到資料，請確認代號是否正確。")
    else:
        close = df["Close"].squeeze()
        spans = [5, 10, 20, 60, 120, 240]
        mas = {f"MA{n}": close.rolling(n).mean() for n in spans}

        last_price = float(close.iloc[-1])
        ma20 = float(mas["MA20"].iloc[-1]) if pd.notna(mas["MA20"].iloc[-1]) else last_price
        ma60 = float(mas["MA60"].iloc[-1]) if pd.notna(mas["MA60"].iloc[-1]) else last_price
        ma240 = float(mas["MA240"].iloc[-1]) if pd.notna(mas["MA240"].iloc[-1]) else last_price

        if last_price > ma20 > ma60 > ma240:
            stage = "第 1 階段：多頭排列（強勢推進）"
        elif last_price > ma60 and ma20 < ma60:
            stage = "第 2 階段：多頭回測支撐"
        elif last_price < ma20 and ma20 > ma60:
            stage = "第 3 階段：高檔轉弱／盤頭"
        elif last_price < ma60 < ma240:
            stage = "第 4 階段：空頭排列（弱勢下跌）"
        else:
            stage = "第 5–8 階段：均線糾結／震盪換手"

        st.subheader(stage)

        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(close.index, close, label="收盤價", linewidth=1.8)
        for name, series in mas.items():
            ax.plot(series.index, series, label=name, linewidth=1.1)
        ax.legend(loc="upper left")
        ax.grid(True, alpha=0.3)
        st.pyplot(fig)
