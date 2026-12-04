from datetime import datetime, timedelta
import re
import time
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests
import streamlit as st
import yfinance as yf

st.set_page_config(
    page_title="股票基本面、布林通道、三大法人與當日波動分析",
    layout="wide",
)
st.title("📈 股票基本面 × 布林通道預估 × 三大法人 × 當日互動波動圖")

# --- 側邊欄參數設定 ---
with st.sidebar:
  st.header("⚙️ 參數設定")
  tickers_input = st.text_input(
      "股票代號（以逗號分隔）",
      value="2330.TW, 2454.TW, SPY, NVDA",
      help="台股上市請加 .TW、上櫃請加 .TWO（支援三大法人查詢）；美股請直接輸入代號。",
  )
  start_date = st.date_input("歷史區間開始日期", value=datetime(2024, 1, 1))
  use_today = st.checkbox("歷史區間結束日期使用今天", value=True)
  custom_end_date = st.date_input(
      "自訂歷史區間結束日期",
      value=datetime.today(),
      disabled=use_today,
  )
  window = st.number_input(
      "移動平均天數 (Window)",
      min_value=5,
      max_value=500,
      value=252,
  )
  chart_style = st.radio(
      "互動圖表價格呈現方式",
      options=["K線圖 (Candlestick)", "收盤價折線圖 (Line)"],
      index=0,
      horizontal=False,
  )
  intraday_interval = st.selectbox(
      "當日波動圖時間顆粒",
      options=["5m", "1m", "15m", "30m"],
      index=0,
      help="5m 適合觀察全日波動節奏；1m 細節最細但資料點較多。",
  )
  amplitude_threshold = st.number_input(
      "當日振幅提醒門檻 (%)",
      min_value=0.5,
      max_value=30.0,
      value=3.0,
      step=0.5,
      help="當（當日最高價 - 當日最低價）/ 當日最低價 達此百分比時，顯示盤中波動提醒。",
  )
  inst_days = st.slider(
      "三大法人查詢天數（僅台股）",
      min_value=5,
      max_value=60,
      value=20,
      step=5,
  )
  run_btn = st.button(
      "🚀 開始分析",
      type="primary",
      use_container_width=True,
  )

  st.divider()
  st.header("⏱️ 盤中自動刷新")
  auto_refresh = st.checkbox(
      "啟用自動刷新（定期更新當日波動圖）",
      value=False,
      help="開啟後會依設定間隔自動重新抓取各檔股票當日分時資料並更新畫面。",
  )
  refresh_interval = st.number_input(
      "刷新間隔（秒）",
      min_value=15,
      max_value=600,
      value=60,
      step=15,
      disabled=not auto_refresh,
  )


@st.cache_data(ttl=3600)
def download_history_with_retry(
    symbol: str, start: str, end: str, retries: int = 3
) -> pd.DataFrame:
  """安全下載歷史股價，含重試與 MultiIndex 欄位處理"""
  for attempt in range(1, retries + 1):
    try:
      data = yf.download(
          symbol,
          start=start,
          end=end,
          progress=False,
          auto_adjust=False,
          threads=False,
      )
      if data is not None and not data.empty:
        if isinstance(data.columns, pd.MultiIndex):
          data.columns = data.columns.get_level_values(0)
        for col in ["Open", "High", "Low", "Close", "Volume"]:
          if col in data.columns:
            data[col] = pd.to_numeric(data[col], errors="coerce")
        data = data.dropna(subset=["High", "Low", "Close"])
        if not data.empty:
          return data
    except Exception:
      pass
    if attempt < retries:
      time.sleep(2)
  return pd.DataFrame()


@st.cache_data(ttl=60)
def download_intraday_data(
    symbol: str, interval: str = "5m"
) -> tuple[pd.DataFrame, str]:
  """下載當日分時波動資料；若無當日資料則自動改抓近 5 日分時作備援"""
  attempts = [
      ("1d", interval, "當日盤中/最近交易日分時"),
      ("5d", "15m" if interval in ("1m", "5m") else interval, "近 5 日分時（備援）"),
  ]
  for period, iv, label in attempts:
    try:
      df = yf.download(
          symbol,
          period=period,
          interval=iv,
          progress=False,
          auto_adjust=False,
          threads=False,
      )
      if df is not None and not df.empty:
        if isinstance(df.columns, pd.MultiIndex):
          df.columns = df.columns.get_level_values(0)
        for col in ["Open", "High", "Low", "Close", "Volume"]:
          if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df.dropna(subset=["High", "Low", "Close"])
        if not df.empty:
          if period == "1d":
            last_day = df.index[-1].date()
            day_df = df[df.index.date == last_day]
            if not day_df.empty:
              return day_df, f"{label}（{last_day}，間隔 {iv}）"
          return df, f"{label}（間隔 {iv}）"
    except Exception:
      continue
  return pd.DataFrame(), "無分時資料"


@st.cache_data(ttl=86400)
def fetch_wikipedia_company_nature(
    ticker_symbol: str, short_name: str = "", long_name: str = ""
) -> str | None:
  """透過維基百科 MediaWiki API 抓取公司性質與業務簡介"""
  headers = {
      "User-Agent": "StockAnalysisApp/1.0 (Streamlit Financial Dashboard)"
  }
  upper_sym = ticker_symbol.strip().upper()
  is_tw = upper_sym.endswith(".TW") or upper_sym.endswith(".TWO")
  clean_code = upper_sym.split(".")[0]

    cleaned = re.sub(
        r"(股份有限公司|有限公司|控股|集團|,?\s*Inc\.?|,?\s*Corp\.?|,?\s*Corporation|,?\s*Ltd\.?|,?\s*Limited|,?\s*Co\.?|,?\s*PLC|,?\s*N\.V\.?)",
        "",
        raw_name,
        flags=re.IGNORECASE,
    )
