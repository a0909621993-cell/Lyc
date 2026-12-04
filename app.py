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

  suffix_pattern = r"(股份有限公司|有限公司|控股|集團|,?\s*Inc\.?|,?\s*Corp\.?|,?\s*Corporation|,?\s*Ltd\.?|,?\s*Limited|,?\s*Co\.?|,?\s*PLC|,?\s*N\.V\.?)"

  def clean_company_name(raw_name: str) -> str:
    if not raw_name:
      return ""
    cleaned = re.sub(suffix_pattern, "", raw_name, flags=re.IGNORECASE)
    return cleaned.strip(" ,.-")

  def query_wiki_extract(lang: str, keyword: str) -> str | None:
    if not keyword:
      return None
    api_url = f"https://{lang}.wikipedia.org/w/api.php"
    try:
      search_params = {
          "action": "query",
          "list": "search",
          "srsearch": keyword,
          "srlimit": 2,
          "format": "json",
      }
      if lang == "zh":
        search_params["variant"] = "zh-tw"

      s_resp = requests.get(
          api_url, params=search_params, headers=headers, timeout=8
      )
      s_resp.raise_for_status()
      search_hits = s_resp.json().get("query", {}).get("search", [])
      if not search_hits:
        return None

      page_title = search_hits[0]["title"]

      extract_params = {
          "action": "query",
          "prop": "extracts",
          "exintro": True,
          "explaintext": True,
          "exsentences": 2,
          "titles": page_title,
          "redirects": 1,
          "format": "json",
      }
      if lang == "zh":
        extract_params["variant"] = "zh-tw"

      e_resp = requests.get(
          api_url, params=extract_params, headers=headers, timeout=8
      )
      e_resp.raise_for_status()
      pages = e_resp.json().get("query", {}).get("pages", {})

      for page_id, page_data in pages.items():
        if str(page_id) == "-1":
          continue
        extract_text = page_data.get("extract", "").strip()
        if not extract_text:
          continue
        if "可能是指" in extract_text or "may refer to" in extract_text.lower():
          continue
        extract_text = re.sub(r"\s+", " ", extract_text)
        max_len = 95 if lang == "zh" else 160
        if len(extract_text) > max_len:
          extract_text = extract_text[:max_len].rstrip("，,、 ") + "..."
        return f"【Wiki｜{page_title}】{extract_text}"
    except Exception:
      return None
    return None

  base_short = clean_company_name(short_name)
  base_long = clean_company_name(long_name)

  queries = []
  if is_tw:
    if base_long:
      queries.append(("zh", base_long))
    if base_short and base_short != base_long:
      queries.append(("zh", base_short))
    queries.append(("zh", f"台股 {clean_code}"))
    if base_long:
      queries.append(("en", base_long))
    if base_short:
      queries.append(("en", base_short))
  else:
    if base_long:
      queries.append(("en", base_long))
    if base_short and base_short != base_long:
      queries.append(("en", base_short))
    queries.append(("en", f"{clean_code} stock"))
    if base_short:
      queries.append(("zh", base_short))

  for lang, kw in queries:
    result = query_wiki_extract(lang, kw)
    if result:
      return result

  return None


@st.cache_data(ttl=3600)
def get_institutional_investors(
    ticker_symbol: str, lookback_days: int = 20
) -> tuple[pd.DataFrame, str]:
  """串接 FinMind API 抓取台股三大法人買賣超資訊（單位：張）"""
  upper_sym = ticker_symbol.strip().upper()
  if not (upper_sym.endswith(".TW") or upper_sym.endswith(".TWO")):
    return pd.DataFrame(), "非台股代號（僅 .TW / .TWO 支援三大法人查詢）"

  stock_id = upper_sym.split(".")[0]
  query_start = (
      datetime.today() - timedelta(days=int(lookback_days * 2.2) + 10)
  ).strftime("%Y-%m-%d")

  url = "https://api.finmindtrade.com/api/v4/data"
  params = {
      "dataset": "TaiwanStockInstitutionalInvestorsBuySell",
      "data_id": stock_id,
      "start_date": query_start,
  }

  try:
    resp = requests.get(url, params=params, timeout=12)
    resp.raise_for_status()
    payload = resp.json()
    raw_data = payload.get("data", [])
    if not raw_data:
      return (
          pd.DataFrame(),
          f"查無 {stock_id} 近期三大法人資料（可能為 ETF 特殊格式或 API 暫無回傳）",
      )

    raw_df = pd.DataFrame(raw_data)
    raw_df["net_shares"] = pd.to_numeric(raw_df["buy"], errors="coerce").fillna(
        0
    ) - pd.to_numeric(raw_df["sell"], errors="coerce").fillna(0)

    def map_investor_group(name: str) -> str:
      if "Foreign" in name:
        return "外資"
      if "Investment_Trust" in name:
        return "投信"
      if "Dealer" in name:
        return "自營商"
      return "其他"

    raw_df["法人類別"] = raw_df["name"].apply(map_investor_group)
    pivot_df = raw_df.pivot_table(
        index="date",
        columns="法人類別",
        values="net_shares",
        aggfunc="sum",
        fill_value=0,
    ).sort_index()

    for col in ["外資", "投信", "自營商"]:
      if col not in pivot_df.columns:
        pivot_df[col] = 0.0

    result_df = (pivot_df[["外資", "投信", "自營商"]] / 1000.0).round(1)
    result_df["三大法人合計"] = result_df.sum(axis=1).round(1)
    result_df = result_df.tail(lookback_days)
    result_df.index.name = "日期"

    return result_df, f"資料來源：FinMind（單位：張，近 {len(result_df)} 個交易日）"
  except Exception as e:
    return pd.DataFrame(), f"三大法人資料連線異常：{e}"


@st.cache_data(ttl=3600)
def get_fundamental_info(ticker_symbol: str) -> dict | None:
  """抓取單一股票基本面指標（公司性質改從維基百科抓取）"""
  try:
    stock = yf.Ticker(ticker_symbol)
    info = stock.info or {}
    bs = stock.balance_sheet

    if not info and (bs is None or bs.empty):
      return None

    currency = info.get("currency", "")
    short_name = info.get("shortName", "")
    long_name = info.get("longName", "")
    sector = info.get("sector", "N/A")
    industry = info.get("industry", "N/A")

    wiki_nature = fetch_wikipedia_company_nature(
        ticker_symbol=ticker_symbol,
        short_name=short_name,
        long_name=long_name,
    )
    if wiki_nature:
      company_nature = wiki_nature
    elif (sector and sector != "N/A") or (industry and industry != "N/A"):
      company_nature = f"{sector} - {industry}（Wiki 無條目）"
    else:
      company_nature = "無資料"

    eps = info.get("trailingEps", None)
    eps_str = (
        f"{eps:.2f} ({currency})" if isinstance(eps, (int, float)) else "N/A"
    )

    pe_ratio = info.get("trailingPE", None)
    pe_str = f"{pe_ratio:.2f}" if isinstance(pe_ratio, (int, float)) else "N/A"

    gross_margin = info.get("grossMargins", None)
    gm_str = (
        f"{gross_margin * 100:.2f}%"
        if isinstance(gross_margin, (int, float))
        else "N/A"
    )

    profit_margin = info.get("profitMargins", None)
    pm_str = (
        f"{profit_margin * 100:.2f}%"
        if isinstance(profit_margin, (int, float))
        else "N/A"
    )

    ca_str = "N/A"
    debt_ratio_str = "N/A"
    if bs is not None and not bs.empty:
      latest_bs = bs.iloc[:, 0]
      if "Current Assets" in latest_bs and pd.notna(latest_bs["Current Assets"]):
        ca_val = float(latest_bs["Current Assets"])
        ca_str = f"{ca_val / 1e8:,.2f} 億 ({currency})"
      if (
          "Total Liabilities Net Minority Interest" in latest_bs
          and "Total Assets" in latest_bs
      ):
        total_liab = latest_bs["Total Liabilities Net Minority Interest"]
        total_assets = latest_bs["Total Assets"]
        if (
            pd.notna(total_liab)
            and pd.notna(total_assets)
            and float(total_assets) != 0
        ):
          debt_ratio_str = (
              f"{(float(total_liab) / float(total_assets)) * 100:.2f}%"
          )

    col_title = f"{ticker_symbol} ({short_name})" if short_name else ticker_symbol

    return {
        "col_title": col_title,
        "metrics": [
            company_nature,
            eps_str,
            pe_str,
            gm_str,
            pm_str,
            ca_str,
            debt_ratio_str,
        ],
    }
  except Exception:
    return None


def compute_analysis(df: pd.DataFrame, window: int) -> tuple[dict, pd.DataFrame]:
  """計算歷史極值、布林通道指標與單檔分析摘要"""
  work_df = df.copy()
  absolute_high = float(work_df["High"].max())
  absolute_low = float(work_df["Low"].min())
  high_date = work_df["High"].idxmax().strftime("%Y-%m-%d")
  low_date = work_df["Low"].idxmin().strftime("%Y-%m-%d")
  current_price = float(work_df["Close"].iloc[-1])

  has_enough_window = len(work_df) >= window
  if has_enough_window:
    work_df["SMA"] = work_df["Close"].rolling(window=window).mean()
    work_df["STD"] = work_df["Close"].rolling(window=window).std()
    work_df["Estimated_High"] = work_df["SMA"] + (2 * work_df["STD"])
    work_df["Estimated_Low"] = work_df["SMA"] - (2 * work_df["STD"])

    latest_sma_val = float(work_df["SMA"].iloc[-1])
    latest_est_high_val = float(work_df["Estimated_High"].iloc[-1])
    latest_est_low_val = float(work_df["Estimated_Low"].iloc[-1])

    latest_sma = f"{latest_sma_val:.2f}"
    latest_est_high = f"{latest_est_high_val:.2f}"
    latest_est_low = f"{latest_est_low_val:.2f}"
  else:
    latest_sma_val = None
    latest_est_high_val = None
    latest_est_low_val = None
    latest_sma = "資料不足"
    latest_est_high = "資料不足"
    latest_est_low = "資料不足"

  summary = {
      "最新收盤價": f"{current_price:.2f}",
      "區間最高價": f"{absolute_high:.2f}",
      "區間最高價日期": high_date,
      "區間最低價": f"{absolute_low:.2f}",
      "區間最低價日期": low_date,
      f"基準均價 (SMA {window}日)": latest_sma,
      "預估壓力高點 (+2SD)": latest_est_high,
      "預估支撐低點 (-2SD)": latest_est_low,
      "has_enough_window": has_enough_window,
      "latest_est_high_val": latest_est_high_val,
      "latest_est_low_val": latest_est_low_val,
  }
  return summary, work_df


def evaluate_intraday_alert(
    ticker_symbol: str,
    intra_df: pd.DataFrame,
    threshold_pct: float,
    est_high_2sd: float | None,
    est_low_2sd: float | None,
    has_bollinger: bool,
) -> dict:
  """彙整當日振幅與最新分時價對歷史布林通道（+2SD / -2SD）的突破/跌破狀態"""
  if intra_df is None or intra_df.empty:
    return {
        "has_data": False,
        "has_alert": False,
        "amp_exceeded": False,
        "broke_upper": False,
        "broke_lower": False,
        "amplitude_pct": 0.0,
        "headline": f"目前無法取得 {ticker_symbol} 分時資料。",
        "details": [],
    }

  day_high = float(intra_df["High"].max())
  day_low = float(intra_df["Low"].min())
  high_time = intra_df["High"].idxmax().strftime("%H:%M")
  low_time = intra_df["Low"].idxmin().strftime("%H:%M")
  latest_price = float(intra_df["Close"].iloc[-1])

  amplitude_pts = day_high - day_low
  amplitude_pct = (amplitude_pts / day_low * 100) if day_low != 0 else 0.0
  amp_exceeded = amplitude_pct >= threshold_pct

  dist_to_high_pct = (
      ((day_high - latest_price) / day_high * 100) if day_high != 0 else 0.0
  )
  dist_from_low_pct = (
      ((latest_price - day_low) / day_low * 100) if day_low != 0 else 0.0
  )
  range_pos_pct = (
      ((latest_price - day_low) / amplitude_pts * 100)
      if amplitude_pts > 0
      else 50.0
  )

  pos_notes = []
  if dist_to_high_pct <= 0.25:
    pos_notes.append(f"接近／觸及當日高點 {day_high:.2f}（{high_time}）")
  if dist_from_low_pct <= 0.25:
    pos_notes.append(f"接近／觸及當日低點 {day_low:.2f}（{low_time}）")
  pos_desc = (
      "、".join(pos_notes)
      if pos_notes
      else f"位於當日高低區間約 {range_pos_pct:.0f}% 位置"
  )

  broke_upper = False
  broke_lower = False
  details = []

  if amp_exceeded:
    details.append(
        f"當日振幅 **{amplitude_pct:.2f}%**（高低點 **{day_low:.2f} ~ {day_high:.2f}**，價差 **{amplitude_pts:.2f}**）已達／超過設定門檻 **{threshold_pct:.2f}%**。"
    )
  else:
    details.append(
        f"當日振幅 **{amplitude_pct:.2f}%**（高低點 **{day_low:.2f} ~ {day_high:.2f}**，價差 **{amplitude_pts:.2f}**），低於門檻 **{threshold_pct:.2f}%**（尚差 {threshold_pct - amplitude_pct:.2f}%）。"
    )

  if has_bollinger and est_high_2sd is not None and est_low_2sd is not None:
    if latest_price > est_high_2sd:
      broke_upper = True
      diff_pts = latest_price - est_high_2sd
      diff_pct = (
          (diff_pts / est_high_2sd * 100) if est_high_2sd != 0 else 0.0
      )
      details.append(
          f"📈 **突破歷史布林通道預估高點 (+2SD)**：最新分時價 **{latest_price:.2f}** 高於預估壓力高點 **{est_high_2sd:.2f}**（超出 **+{diff_pts:.2f}** / **+{diff_pct:.2f}%**）。"
      )
    elif latest_price < est_low_2sd:
      broke_lower = True
      diff_pts = est_low_2sd - latest_price
      diff_pct = (diff_pts / est_low_2sd * 100) if est_low_2sd != 0 else 0.0
      details.append(
          f"📉 **跌破歷史布林通道預估低點 (-2SD)**：最新分時價 **{latest_price:.2f}** 低於預估支撐低點 **{est_low_2sd:.2f}**（跌破 **-{diff_pts:.2f}** / **-{diff_pct:.2f}%**）。"
      )
    else:
      up_gap_pct = (
          ((est_high_2sd - latest_price) / latest_price * 100)
          if latest_price != 0
          else 0.0
      )
      dn_gap_pct = (
          ((latest_price - est_low_2sd) / latest_price * 100)
          if latest_price != 0
          else 0.0
      )
      details.append(
          f"在歷史布林通道區間內（支撐 **-2SD {est_low_2sd:.2f}** ~ 壓力 **+2SD {est_high_2sd:.2f}**）：距上界尚有 **{up_gap_pct:.2f}%**，距下界尚有 **{dn_gap_pct:.2f}%**。"
      )
  else:
    details.append(
        "歷史交易日數不足設定的 Window，暫無完整布林通道（+2SD / -2SD）可供比對。"
    )

  details.append(f"最新分時價 **{latest_price:.2f}**（{pos_desc}）。")

  has_alert = amp_exceeded or broke_upper or broke_lower
  alert_tags = []
  if amp_exceeded:
    alert_tags.append("振幅超標")
  if broke_upper:
    alert_tags.append("突破 +2SD")
  if broke_lower:
    alert_tags.append("跌破 -2SD")

  headline = (
      f"🚨 **{ticker_symbol} 盤中提醒（{'／'.join(alert_tags)}）**"
      if has_alert
      else f"🔔 **{ticker_symbol} 盤中波動狀態正常**"
  )

  return {
      "has_data": True,
      "has_alert": has_alert,
      "amp_exceeded": amp_exceeded,
      "broke_upper": broke_upper,
      "broke_lower": broke_lower,
      "amplitude_pct": amplitude_pct,
      "headline": headline,
      "details": details,
  }


def render_institutional_section(
    ticker_symbol: str, inst_df: pd.DataFrame, inst_desc: str
):
  """繪製三大法人買賣超互動圖表與明細表（Plotly）"""
  st.markdown(f"#### 🏦 {ticker_symbol} 三大法人買賣超動向（{inst_desc}）")

  if inst_df is None or inst_df.empty:
    st.info(inst_desc)
    return

  latest_date = inst_df.index[-1]
  latest_row = inst_df.iloc[-1]
  period_sum = inst_df.sum()

  c1, c2, c3, c4 = st.columns(4)
  c1.metric(
      f"外資（{latest_date}）",
      f"{latest_row['外資']:+,.1f} 張",
      f"區間累計 {period_sum['外資']:+,.1f} 張",
      delta_color="inverse",
  )
  c2.metric(
      f"投信（{latest_date}）",
      f"{latest_row['投信']:+,.1f} 張",
      f"區間累計 {period_sum['投信']:+,.1f} 張",
      delta_color="inverse",
  )
  c3.metric(
      f"自營商（{latest_date}）",
      f"{latest_row['自營商']:+,.1f} 張",
      f"區間累計 {period_sum['自營商']:+,.1f} 張",
      delta_color="inverse",
  )
  c4.metric(
      f"三大法人合計（{latest_date}）",
      f"{latest_row['三大法人合計']:+,.1f} 張",
      f"區間累計 {period_sum['三大法人合計']:+,.1f} 張",
      delta_color="inverse",
  )

  fig = go.Figure()
  investor_styles = [
      ("外資", "#2563eb"),
      ("投信", "#f59e0b"),
      ("自營商", "#8b5cf6"),
  ]
  for name, color in investor_styles:
    fig.add_trace(
        go.Bar(
            x=inst_df.index,
            y=inst_df[name],
            name=name,
            marker_color=color,
            hovertemplate=f"日期：%{{x}}<br>{name}：%{{y:+,.1f}} 張<extra></extra>",
        )
    )

  fig.add_trace(
      go.Scatter(
          x=inst_df.index,
          y=inst_df["三大法人合計"],
          name="三大法人合計",
          mode="lines+markers",
          line=dict(color="#ef4444", width=2.2),
          marker=dict(size=6),
          hovertemplate="日期：%{x}<br>三大法人合計：%{y:+,.1f} 張<extra></extra>",
      )
  )

  fig.add_hline(y=0, line_width=1, line_dash="dash", line_color="gray")
  fig.update_layout(
      title=f"{ticker_symbol} 近 {len(inst_df)} 個交易日三大法人買賣超（張）",
      barmode="group",
      xaxis_title="交易日期",
      yaxis_title="買賣超（張）",
      hovermode="x unified",
      height=400,
      margin=dict(l=20, r=20, t=50, b=20),
      legend=dict(
          orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1
      ),
  )
  fig.update_xaxes(type="category")
  st.plotly_chart(
      fig, use_container_width=True, key=f"inst_plotly_{ticker_symbol}"
  )

  col_exp, col_dl = st.columns([3, 1])
  with col_exp:
    with st.expander(f"檢視 {ticker_symbol} 三大法人每日買賣超明細（張）"):
      st.dataframe(inst_df.iloc[::-1], use_container_width=True)
  with col_dl:
    st.download_button(
        f"📥 匯出 {ticker_symbol} 三大法人 (CSV)",
        data=inst_df.to_csv().encode("utf-8-sig"),
        file_name=f"{ticker_symbol}_三大法人買賣超.csv",
        mime="text/csv",
        key=f"dl_inst_{ticker_symbol}",
        use_container_width=True,
    )


def render_bollinger_chart(
    ticker_symbol: str,
    calc_df: pd.DataFrame,
    window: int,
    end_label: str,
    use_candlestick: bool = True,
):
  """使用 Plotly 繪製互動式歷史 K 線 / 收盤價與布林通道高低點預估圖"""
  date_labels = calc_df.index.strftime("%Y-%m-%d")
  has_volume = (
      "Volume" in calc_df.columns and calc_df["Volume"].fillna(0).sum() > 0
  )

  fig = make_subplots(
      rows=2 if has_volume else 1,
      cols=1,
      shared_xaxes=True,
      vertical_spacing=0.06,
      row_heights=[0.76, 0.24] if has_volume else [1.0],
  )

  if {"SMA", "Estimated_High", "Estimated_Low"}.issubset(calc_df.columns):
    fig.add_trace(
        go.Scatter(
            x=date_labels,
            y=calc_df["Estimated_High"],
            name="預估壓力高點 (+2SD)",
            mode="lines",
            line=dict(color="rgba(220, 38, 38, 0.75)", width=1.4),
            hovertemplate="預估高點 (+2SD)：%{y:.2f}<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=date_labels,
            y=calc_df["Estimated_Low"],
            name="預估支撐低點 (-2SD)",
            mode="lines",
            line=dict(color="rgba(22, 163, 74, 0.75)", width=1.4),
            fill="tonexty",
            fillcolor="rgba(148, 163, 184, 0.16)",
            hovertemplate="預估低點 (-2SD)：%{y:.2f}<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=date_labels,
            y=calc_df["SMA"],
            name=f"{window}日均線 (SMA)",
            mode="lines",
            line=dict(color="#2563eb", width=1.5, dash="dash"),
            hovertemplate=f"SMA({window})：%{{y:.2f}}<extra></extra>",
        ),
        row=1,
        col=1,
    )

  if use_candlestick and {"Open", "High", "Low", "Close"}.issubset(
      calc_df.columns
  ):
    fig.add_trace(
        go.Candlestick(
            x=date_labels,
            open=calc_df["Open"],
            high=calc_df["High"],
            low=calc_df["Low"],
            close=calc_df["Close"],
            name="日 K 線",
            increasing_line_color="#ef4444",
            decreasing_line_color="#22c55e",
        ),
        row=1,
        col=1,
    )
  else:
    fig.add_trace(
        go.Scatter(
            x=date_labels,
            y=calc_df["Close"],
            name="收盤價",
            mode="lines",
            line=dict(color="#111827", width=1.8),
            hovertemplate="收盤價：%{y:.2f}<extra></extra>",
        ),
        row=1,
        col=1,
    )

  if has_volume:
    vol_colors = np.where(
        calc_df["Close"] >= calc_df["Open"]
        if "Open" in calc_df.columns
        else calc_df["Close"].diff().fillna(0) >= 0,
        "rgba(239, 68, 68, 0.6)",
        "rgba(34, 197, 94, 0.6)",
    )
    fig.add_trace(
        go.Bar(
            x=date_labels,
            y=calc_df["Volume"].fillna(0),
            name="成交量",
            marker_color=vol_colors,
            hovertemplate="成交量：%{y:,.0f}<extra></extra>",
        ),
        row=2,
        col=1,
    )
    fig.update_yaxes(title_text="成交量", row=2, col=1)

  fig.update_layout(
      title=f"{ticker_symbol} 歷史走勢與布林通道預估模型（截至 {end_label}）",
      yaxis_title="價格",
      hovermode="x unified",
      xaxis_rangeslider_visible=False,
      height=540 if has_volume else 430,
      margin=dict(l=20, r=20, t=55, b=20),
      legend=dict(
          orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1
      ),
  )
  fig.update_xaxes(type="category", nticks=12)
  st.plotly_chart(fig, use_container_width=True, key=f"bb_plotly_{ticker_symbol}")


def render_intraday_volatility(
    ticker_symbol: str,
    intra_df: pd.DataFrame,
    source_desc: str,
    threshold_pct: float,
    est_high_2sd: float | None,
    est_low_2sd: float | None,
    has_bollinger: bool,
    use_candlestick: bool = True,
):
  """使用 Plotly 繪製互動式當日波動圖並顯示盤中波動提醒"""
  st.markdown(
      f"#### ⚡ {ticker_symbol} 當日互動波動圖與盤中提醒（{source_desc}）"
  )

  if intra_df is None or intra_df.empty:
    st.info(
        "目前無法取得該股票的分時波動資料（可能處於休市或資料源暫時無回應）。"
    )
    return

  alert_info = evaluate_intraday_alert(
      ticker_symbol=ticker_symbol,
      intra_df=intra_df,
      threshold_pct=threshold_pct,
      est_high_2sd=est_high_2sd,
      est_low_2sd=est_low_2sd,
      has_bollinger=has_bollinger,
  )

  banner_body = f"{alert_info['headline']}\n\n" + "\n".join(
      f"- {line}" for line in alert_info["details"]
  )
  if alert_info["has_alert"]:
    st.warning(banner_body)
  else:
    st.info(banner_body)

  work = intra_df.copy()
  day_high = float(work["High"].max())
  day_low = float(work["Low"].min())
  high_time = work["High"].idxmax().strftime("%H:%M")
  low_time = work["Low"].idxmin().strftime("%H:%M")
  latest_price = float(work["Close"].iloc[-1])
  open_price = (
      float(work["Open"].iloc[0])
      if "Open" in work.columns and pd.notna(work["Open"].iloc[0])
      else float(work["Close"].iloc[0])
  )

  amplitude_pts = day_high - day_low
  amplitude_pct = alert_info["amplitude_pct"]
  change_pct = (
      ((latest_price - open_price) / open_price * 100)
      if open_price != 0
      else 0.0
  )

  if has_bollinger and est_high_2sd is not None and est_low_2sd is not None:
    if alert_info["broke_upper"]:
      bb_status_label = "突破 +2SD"
      bb_delta = f"最新 {latest_price:.2f} > 高界 {est_high_2sd:.2f}"
    elif alert_info["broke_lower"]:
      bb_status_label = "跌破 -2SD"
      bb_delta = f"最新 {latest_price:.2f} < 低界 {est_low_2sd:.2f}"
    else:
      bb_status_label = "通道區間內"
      bb_delta = f"-2SD {est_low_2sd:.2f} ~ +2SD {est_high_2sd:.2f}"
  else:
    bb_status_label = "資料不足"
    bb_delta = "需達 Window 天數"

  m1, m2, m3, m4, m5 = st.columns(5)
  m1.metric(
      "最新分時價", f"{latest_price:.2f}", f"相對首筆 {change_pct:+.2f}%"
  )
  m2.metric("當日最高價", f"{day_high:.2f}", f"出現於 {high_time}")
  m3.metric("當日最低價", f"{day_low:.2f}", f"出現於 {low_time}")
  m4.metric(
      "當日高低振幅",
      f"{amplitude_pct:.2f}%",
      f"價差 {amplitude_pts:.2f}（門檻 {threshold_pct:.1f}%）",
  )
  m5.metric("布林通道狀態", bb_status_label, bb_delta)

  typical_price = (work["High"] + work["Low"] + work["Close"]) / 3.0
  has_volume = "Volume" in work.columns and work["Volume"].fillna(0).sum() > 0
  if has_volume:
    vol = work["Volume"].fillna(0)
    cum_vol = vol.cumsum().replace(0, np.nan)
    vwap = (typical_price * vol).cumsum() / cum_vol
    vwap_label = "盤中均價 (VWAP)"
  else:
    vwap = typical_price.expanding().mean()
    vwap_label = "累計平均價"

  time_labels = work.index.strftime("%Y-%m-%d %H:%M")

  fig = make_subplots(
      rows=2 if has_volume else 1,
      cols=1,
      shared_xaxes=True,
      vertical_spacing=0.06,
      row_heights=[0.76, 0.24] if has_volume else [1.0],
  )

  if use_candlestick and {"Open", "High", "Low", "Close"}.issubset(work.columns):
    fig.add_trace(
        go.Candlestick(
            x=time_labels,
            open=work["Open"],
            high=work["High"],
            low=work["Low"],
            close=work["Close"],
            name="分時 K 棒",
            increasing_line_color="#ef4444",
            decreasing_line_color="#22c55e",
        ),
        row=1,
        col=1,
    )
  else:
    fig.add_trace(
        go.Scatter(
            x=time_labels,
            y=work["Close"],
            name="分時收盤價",
            mode="lines+markers",
            line=dict(color="#111827", width=2),
            marker=dict(size=4),
            hovertemplate="分時價：%{y:.2f}<extra></extra>",
        ),
        row=1,
        col=1,
    )

  fig.add_trace(
      go.Scatter(
          x=time_labels,
          y=vwap,
          name=vwap_label,
          mode="lines",
          line=dict(color="#d97706", width=1.6, dash="dash"),
          hovertemplate=f"{vwap_label}：%{{y:.2f}}<extra></extra>",
      ),
      row=1,
      col=1,
  )

  fig.add_hline(
      y=day_high,
      line_dash="dot",
      line_color="#dc2626",
      line_width=1.2,
      annotation_text=f"當日高點 {day_high:.2f}",
      annotation_position="top left",
      row=1,
      col=1,
  )
  fig.add_hline(
      y=day_low,
      line_dash="dot",
      line_color="#16a34a",
      line_width=1.2,
      annotation_text=f"當日低點 {day_low:.2f}",
      annotation_position="bottom left",
      row=1,
      col=1,
  )

  if has_bollinger and est_high_2sd is not None and est_low_2sd is not None:
    fig.add_hline(
        y=est_high_2sd,
        line_dash="dashdot",
        line_color="#991b1b",
        line_width=1.3,
        annotation_text=f"歷史 +2SD {est_high_2sd:.2f}",
        annotation_position="top right",
        row=1,
        col=1,
    )
    fig.add_hline(
        y=est_low_2sd,
        line_dash="dashdot",
        line_color="#166534",
        line_width=1.3,
        annotation_text=f"歷史 -2SD {est_low_2sd:.2f}",
        annotation_position="bottom right",
        row=1,
        col=1,
    )

  if has_volume:
    vol_colors = np.where(
        work["Close"] >= work["Open"]
        if "Open" in work.columns
        else work["Close"].diff().fillna(0) >= 0,
        "rgba(239, 68, 68, 0.65)",
        "rgba(34, 197, 94, 0.65)",
    )
    fig.add_trace(
        go.Bar(
            x=time_labels,
            y=work["Volume"].fillna(0),
            name="分時成交量",
            marker_color=vol_colors,
            hovertemplate="成交量：%{y:,.0f}<extra></extra>",
        ),
        row=2,
        col=1,
    )
    fig.update_yaxes(title_text="成交量", row=2, col=1)

  title_tags = []
  if alert_info["amp_exceeded"]:
    title_tags.append(f"AMP>={threshold_pct:.1f}%")
  if alert_info["broke_upper"]:
    title_tags.append("BREAK +2SD")
  if alert_info["broke_lower"]:
    title_tags.append("BREAK -2SD")
  title_suffix = f" [{' | '.join(title_tags)}]" if title_tags else ""

  fig.update_layout(
      title=f"{ticker_symbol} 當日分時波動互動圖（{source_desc}）{title_suffix}",
      yaxis_title="價格",
      hovermode="x unified",
      xaxis_rangeslider_visible=False,
      height=520 if has_volume else 410,
      margin=dict(l=20, r=20, t=55, b=20),
      legend=dict(
          orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1
      ),
  )
  fig.update_xaxes(type="category", nticks=10)
  st.plotly_chart(
      fig, use_container_width=True, key=f"intra_plotly_{ticker_symbol}"
  )


def run_full_analysis():
  """執行完整分析並存入 session_state"""
  end_date_str = (
      datetime.today().strftime("%Y-%m-%d")
      if use_today
      else custom_end_date.strftime("%Y-%m-%d")
  )
  start_date_str = start_date.strftime("%Y-%m-%d")
  tickers = [t.strip().upper() for t in tickers_input.split(",") if t.strip()]

  if not tickers:
    st.session_state["analysis_bundle"] = None
    st.error("❌ 請至少輸入一個股票代號（例如 2330.TW 或 SPY）。")
    return

  index_labels = [
      "公司性質 (Wiki)",
      "每股盈餘 (EPS)",
      "本益比 (P/E)",
      "毛利率",
      "淨利率",
      "流動資產 (最新期)",
      "負債率 (總負債/總資產)",
  ]
  combined_fundamentals = {}
  per_ticker_results = {}

  progress = st.progress(0, text="準備抓取資料...")
  total_steps = len(tickers)

  for idx, t in enumerate(tickers):
    progress.progress(
        idx / total_steps,
        text=f"⏳ 正在分析 {t} 維基百科簡介、基本面、三大法人與波動圖（{idx + 1}/{total_steps}）...",
    )

    fund_info = get_fundamental_info(t)
    if fund_info:
      combined_fundamentals[fund_info["col_title"]] = fund_info["metrics"]

    hist_df = download_history_with_retry(t, start_date_str, end_date_str)
    intra_df, intra_desc = download_intraday_data(t, interval=intraday_interval)
    inst_df, inst_desc = get_institutional_investors(
        t, lookback_days=int(inst_days)
    )

    if hist_df.empty:
      per_ticker_results[t] = {
          "status": "empty",
          "message": f"❌ {t} 在 {start_date_str} ~ {end_date_str} 期間無法取得歷史股價資料。",
          "intra_df": intra_df,
          "intra_desc": intra_desc,
          "inst_df": inst_df,
          "inst_desc": inst_desc,
      }
    else:
      summary, calc_df = compute_analysis(hist_df, window=int(window))
      per_ticker_results[t] = {
          "status": "ok",
          "summary": summary,
          "calc_df": calc_df,
          "intra_df": intra_df,
          "intra_desc": intra_desc,
          "inst_df": inst_df,
          "inst_desc": inst_desc,
      }

    if idx < len(tickers) - 1:
      time.sleep(0.5)

  progress.progress(1.0, text="✅ 分析完成")
  time.sleep(0.2)
  progress.empty()

  fund_df = (
      pd.DataFrame(combined_fundamentals, index=index_labels)
      if combined_fundamentals
      else pd.DataFrame()
  )
  if not fund_df.empty:
    fund_df.index.name = "財務指標"

  st.session_state["analysis_bundle"] = {
      "tickers": tickers,
      "start_date_str": start_date_str,
      "end_date_str": end_date_str,
      "window": int(window),
      "intraday_interval": intraday_interval,
      "fund_df": fund_df,
      "per_ticker_results": per_ticker_results,
      "last_updated": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
  }


def refresh_intraday_only():
  """僅重新抓取各檔股票的當日波動資料，保留既有基本面、三大法人與歷史分析結果"""
  bundle = st.session_state.get("analysis_bundle")
  if not bundle:
    return

  download_intraday_data.clear()
  tickers = bundle["tickers"]
  iv = bundle.get("intraday_interval", intraday_interval)
  per_ticker_results = bundle["per_ticker_results"]

  for t in tickers:
    intra_df, intra_desc = download_intraday_data(t, interval=iv)
    if t in per_ticker_results:
      per_ticker_results[t]["intra_df"] = intra_df
      per_ticker_results[t]["intra_desc"] = intra_desc

  bundle["last_updated"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
  st.session_state["analysis_bundle"] = bundle


# --- 觸發完整分析或自動刷新 ---
if run_btn:
  st.session_state["last_refresh_ts"] = time.time()
  run_full_analysis()
elif auto_refresh and st.session_state.get("analysis_bundle") is None:
  st.session_state["last_refresh_ts"] = time.time()
  run_full_analysis()


bundle = st.session_state.get("analysis_bundle")
use_candlestick = chart_style.startswith("K線圖")

if bundle:
  tickers = bundle["tickers"]
  start_date_str = bundle["start_date_str"]
  end_date_str = bundle["end_date_str"]
  win = bundle["window"]
  fund_df = bundle["fund_df"]
  per_ticker_results = bundle["per_ticker_results"]
  last_updated = bundle.get("last_updated", "")

  status_text = (
      f"🕒 最後更新時間：**{last_updated}**"
      f" ｜ 🎯 振幅提醒門檻：**{float(amplitude_threshold):.1f}%**"
      " ｜ 📐 比對基準：**布林通道 ±2SD**"
      + (
          f" ｜ 🟢 自動刷新已啟用（每 {int(refresh_interval)} 秒更新當日波動圖）"
          if auto_refresh
          else " ｜ ⚪ 自動刷新已關閉"
      )
  )
  st.caption(status_text)

  # 1. 全檔基本面比較總表
  if not fund_df.empty:
    st.subheader("📋 股票基本面比較總表")
    st.table(fund_df)
    st.download_button(
        "📥 下載基本面比較總表 (CSV)",
        data=fund_df.to_csv().encode("utf-8-sig"),
        file_name=f"股票基本面比較表_{end_date_str}.csv",
        mime="text/csv",
        key="download_all_fundamentals",
    )

  st.divider()
  st.subheader(
      "🗂️ 多檔股票分頁詳情、三大法人籌碼、互動波動圖與獨立匯出"
  )

  # 2. 多檔股票 Tab 分頁切換
  tab_titles = []
  for t in tickers:
    res = per_ticker_results.get(t, {})
    summary = res.get("summary", {})
    alert_eval = evaluate_intraday_alert(
        ticker_symbol=t,
        intra_df=res.get("intra_df", pd.DataFrame()),
        threshold_pct=float(amplitude_threshold),
        est_high_2sd=summary.get("latest_est_high_val"),
        est_low_2sd=summary.get("latest_est_low_val"),
        has_bollinger=bool(summary.get("has_enough_window", False)),
    )
    alert_prefix = "🚨 " if alert_eval["has_alert"] else ""
    tab_titles.append(f"{alert_prefix}📌 {t}")

  tabs = st.tabs(tab_titles)

  for tab, t in zip(tabs, tickers):
    with tab:
      res = per_ticker_results.get(t)
      if not res:
        st.warning(f"❌ 找不到 {t} 的分析資料。")
        continue

      summary = res.get("summary", {})

      # 區塊 A：當日互動波動圖與盤中波動提醒
      render_intraday_volatility(
          ticker_symbol=t,
          intra_df=res.get("intra_df", pd.DataFrame()),
          source_desc=res.get("intra_desc", "無分時資料"),
          threshold_pct=float(amplitude_threshold),
          est_high_2sd=summary.get("latest_est_high_val"),
          est_low_2sd=summary.get("latest_est_low_val"),
          has_bollinger=bool(summary.get("has_enough_window", False)),
          use_candlestick=use_candlestick,
      )

      st.divider()

      # 區塊 B：台股三大法人買賣超資訊與互動圖表
      render_institutional_section(
          ticker_symbol=t,
          inst_df=res.get("inst_df", pd.DataFrame()),
          inst_desc=res.get("inst_desc", "無三大法人資料"),
      )

      st.divider()

      # 區塊 C：歷史極值與布林通道高低點預估（Plotly 互動圖）
      if res["status"] != "ok":
        st.warning(res["message"])
        continue

      calc_df = res["calc_df"]

      st.markdown(
          f"#### 📉 {t} 歷史極值與布林通道（{start_date_str} ~ {end_date_str}）"
      )

      r1_c1, r1_c2, r1_c3 = st.columns(3)
      r1_c1.metric("最新收盤價", summary["最新收盤價"])
      r1_c2.metric(
          "區間最高價", summary["區間最高價"], f"發生於 {summary['區間最高價日期']}"
      )
      r1_c3.metric(
          "區間最低價", summary["區間最低價"], f"發生於 {summary['區間最低價日期']}"
      )

      if summary["has_enough_window"]:
        r2_c1, r2_c2, r2_c3 = st.columns(3)
        r2_c1.metric(
            f"基準均價 (SMA {win}日)", summary[f"基準均價 (SMA {win}日)"]
        )
        r2_c2.metric("預估壓力高點 (+2SD)", summary["預估壓力高點 (+2SD)"])
        r2_c3.metric("預估支撐低點 (-2SD)", summary["預估支撐低點 (-2SD)"])
      else:
        st.info(
            f"⚠️ 有效交易日（{len(calc_df)} 天）少於設定的 window={win} 天，"
            "目前僅顯示歷史極值，尚未產生完整布林通道上下界。"
        )

      render_bollinger_chart(
          t,
          calc_df,
          window=win,
          end_label=end_date_str,
          use_candlestick=use_candlestick,
      )

      # 區塊 D：單檔獨立匯出
      internal_keys = {
          "has_enough_window",
          "latest_est_high_val",
          "latest_est_low_val",
      }
      summary_rows = [
          {"項目": k, "數值": v}
          for k, v in summary.items()
          if k not in internal_keys
      ]
      summary_df = pd.DataFrame(summary_rows)

      history_export_df = calc_df.copy()
      history_export_df.index = history_export_df.index.strftime("%Y-%m-%d")
      history_export_df.index.name = "Date"

      dl_col1, dl_col2 = st.columns(2)
      with dl_col1:
        st.download_button(
            f"📄 匯出 {t} 分析摘要 (CSV)",
            data=summary_df.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"{t}_分析摘要_{start_date_str}_{end_date_str}.csv",
            mime="text/csv",
            key=f"dl_summary_{t}",
            use_container_width=True,
        )
      with dl_col2:
        st.download_button(
            f"📊 匯出 {t} 歷史股價與指標 (CSV)",
            data=history_export_df.to_csv().encode("utf-8-sig"),
            file_name=f"{t}_歷史股價與布林通道_{start_date_str}_{end_date_str}.csv",
            mime="text/csv",
            key=f"dl_hist_{t}",
            use_container_width=True,
        )

      with st.expander(f"檢視 {t} 歷史股價與指標明細"):
        st.dataframe(history_export_df.tail(30), use_container_width=True)

  # --- 自動刷新計時器 ---
  if auto_refresh:
    last_ts = st.session_state.get("last_refresh_ts", time.time())
    elapsed = time.time() - last_ts
    remaining = max(0, int(refresh_interval - elapsed))
    countdown_slot = st.sidebar.empty()
    countdown_slot.caption(f"⏳ 下次更新當日波動圖約剩 {remaining} 秒")

    time.sleep(1)
    if time.time() - last_ts >= int(refresh_interval):
      st.session_state["last_refresh_ts"] = time.time()
      refresh_intraday_only()
    st.rerun()
else:
  st.info("👈 請在左側設定股票代號與參數後，點擊「開始分析」。")
