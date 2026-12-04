import json
from pathlib import Path
import time
import feedparser
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import yfinance as yf

try:
  from qfin.simulations import GeometricBrownianMotion
except ImportError:

  class GeometricBrownianMotion:

    def __init__(self, s0: float, mu: float, sigma: float, dt: float, T: float):
      n_steps = max(int(round(T / dt)), 1)
      z = np.random.normal(0.0, 1.0, size=n_steps)
      log_ret = (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z
      self.simulated_path = np.concatenate(
          [[s0], s0 * np.exp(np.cumsum(log_ret))]
      )


st.set_page_config(
    page_title="Live Quant Regime & News Forecaster",
    layout="wide",
)

DEFAULT_SECTOR_MAP = {
    "LEMONTREE.NS": "^NSEI",
    "INDHOTEL.NS": "^NSEI",
    "IRCTC.NS": "^NSEI",
    "TCS.NS": "^CNXIT",
    "INFY.NS": "^CNXIT",
    "WIPRO.NS": "^CNXIT",
    "HCLTECH.NS": "^CNXIT",
    "TECHM.NS": "^CNXIT",
    "HDFCBANK.NS": "^NSEBANK",
    "ICICIBANK.NS": "^NSEBANK",
    "SBIN.NS": "^NSEBANK",
    "AXISBANK.NS": "^NSEBANK",
    "KOTAKBANK.NS": "^NSEBANK",
    "M&M.NS": "^CNXAUTO",
    "MARUTI.NS": "^CNXAUTO",
    "EICHERMOT.NS": "^CNXAUTO",
    "HEROMOTOCO.NS": "^CNXAUTO",
    "SUNPHARMA.NS": "^CNXPHARMA",
    "CIPLA.NS": "^CNXPHARMA",
    "DRREDDY.NS": "^CNXPHARMA",
    "APOLLOHOSP.NS": "^CNXPHARMA",
    "HINDUNILVR.NS": "^CNXFMCG",
    "ITC.NS": "^CNXFMCG",
    "NESTLEIND.NS": "^CNXFMCG",
    "TITAN.NS": "^NSEI",
    "RELIANCE.NS": "^NSEI",
    "NTPC.NS": "^NSEI",
    "POWERGRID.NS": "^NSEI",
    "TATASTEEL.NS": "^CNXMETAL",
    "JSWSTEEL.NS": "^CNXMETAL",
    "HINDALCO.NS": "^CNXMETAL",
    "BHARTIARTL.NS": "^NSEI",
}


@st.cache_data
def load_trained_params(path: str = "calibrated_params.json") -> dict:
  p = Path(path)
  if p.exists():
    try:
      return json.loads(p.read_text())
    except Exception:
      pass
  return {"tickers": {}}


@st.cache_resource
def get_sentiment_analyzer() -> SentimentIntensityAnalyzer:
  sa = SentimentIntensityAnalyzer()
  sa.lexicon.update({
      "downgrade": -2.6,
      "sebi": -1.5,
      "penalty": -2.5,
      "raid": -3.0,
      "margin pressure": -2.2,
      "attrition": -1.6,
      "guidance cut": -3.0,
      "slump": -2.4,
      "plunge": -2.8,
      "default": -2.8,
      "order win": 2.5,
      "upgrade": 2.4,
      "buyback": 2.1,
      "dividend": 1.6,
      "beat estimates": 2.6,
      "expansion": 1.8,
      "occupancy": 1.4,
      "surge": 2.2,
      "rally": 2.1,
  })
  return sa


def simulate_regime_switching_sector_paths(
    s0: float,
    sector_paths: np.ndarray,
    sector_beta: float,
    normal_mu: float,
    normal_vol: float,
    stress_mu: float,
    stress_vol: float,
    stress_prob_init: float = 0.20,
    p_stay_normal: float = 0.95,
    p_stay_stress: float = 0.85,
    dt: float = 1 / 252,
    seed: int = 42,
) -> np.ndarray:
  rng = np.random.default_rng(seed)
  n_paths, n_steps = sector_paths.shape
  sec_log_ret = np.diff(np.log(sector_paths), axis=1, prepend=0.0)

  stock_paths = np.zeros((n_paths, n_steps))
  stock_paths[:, 0] = s0
  regimes = (rng.random(n_paths) < stress_prob_init).astype(int)

  for t in range(1, n_steps):
    u = rng.random(n_paths)
    next_regimes = regimes.copy()
    norm_mask = regimes == 0
    stress_mask = regimes == 1

    next_regimes[norm_mask] = np.where(u[norm_mask] > p_stay_normal, 1, 0)
    next_regimes[stress_mask] = np.where(u[stress_mask] <= p_stay_stress, 1, 0)
    regimes = next_regimes

    mu_t = np.where(regimes == 0, normal_mu, stress_mu)
    vol_t = np.where(regimes == 0, normal_vol, stress_vol)
    idio = rng.normal(0.0, 1.0, size=n_paths)

    step_ret = (
        (mu_t - 0.5 * vol_t**2) * dt
        + vol_t * np.sqrt(dt) * idio
        + sector_beta * sec_log_ret[:, t]
    )
    stock_paths[:, t] = stock_paths[:, t - 1] * np.exp(step_ret)

  return stock_paths


@st.cache_data(ttl=300)
def load_calibration_data(ticker: str, sector: str) -> pd.DataFrame:
  stock_hist = yf.Ticker(ticker).history(period="1y")["Close"].dropna()
  sec_hist = yf.Ticker(sector).history(period="1y")["Close"].dropna()
  df = (
      stock_hist.to_frame("stock")
      .join(sec_hist.to_frame("sector"), how="inner")
      .dropna()
  )
  df["stock_ret"] = np.log(df["stock"] / df["stock"].shift(1))
  df["sec_ret"] = np.log(df["sector"] / df["sector"].shift(1))
  return df.dropna()


@st.cache_data(ttl=120)
def fetch_live_macro_signals() -> dict:
  macro_syms = {
      "vix": "^INDIAVIX",
      "usdinr": "INR=X",
      "crude": "CL=F",
      "us10y": "^TNX",
  }
  out = {}
  for key, sym in macro_syms.items():
    try:
      hist = yf.Ticker(sym).history(period="1mo")["Close"].dropna()
      latest = float(hist.iloc[-1])
      prev = float(hist.iloc[-6]) if len(hist) >= 6 else float(hist.iloc[0])
      if key == "vix":
        chg = (latest - prev) / 100.0
        pct_5d = ((latest / prev) - 1.0) * 100.0
      else:
        chg = float(np.log(latest / prev))
        pct_5d = ((latest / prev) - 1.0) * 100.0
      out[key] = {"level": latest, "chg_5d": chg, "pct_5d": pct_5d}
    except Exception:
      out[key] = {"level": np.nan, "chg_5d": 0.0, "pct_5d": 0.0}
  return out


@st.cache_data(ttl=120)
def fetch_live_news_signals(ticker: str) -> tuple[float, list[dict]]:
  sa = get_sentiment_analyzer()
  clean_name = ticker.replace(".NS", "")
  headlines = []

  try:
    for item in yf.Ticker(ticker).news[:10]:
      title = item.get("title") or item.get("content", {}).get("title", "")
      link = item.get("link") or item.get("content", {}).get("canonicalUrl", {}).get("url", "")
      if title:
        headlines.append((title.strip(), link, "Yahoo Finance"))
  except Exception:
    pass

  try:
    rss_url = (
        f"https://news.google.com/rss/search?q={clean_name}+NSE+stock&hl=en-IN&gl=IN&ceid=IN:en"
    )
    feed = feedparser.parse(rss_url)
    for entry in feed.entries[:10]:
      headlines.append((entry.title.strip(), getattr(entry, "link", ""), "Google News"))
  except Exception:
    pass

  seen = set()
  scored = []
  for title, link, source in headlines:
    key = title.lower()
    if key not in seen:
      seen.add(key)
      score = float(sa.polarity_scores(title)["compound"])
      scored.append({
          "title": title,
          "score": score,
          "source": source,
          "link": link,
      })

  avg_sent = float(np.mean([x["score"] for x in scored])) if scored else 0.0
  return avg_sent, scored[:8]


def fetch_live_spot(ticker: str, fallback: float) -> float:
  try:
    info = yf.Ticker(ticker).fast_info
    price = info.get("lastPrice") or info.get("regularMarketPrice")
    if price is not None and float(price) > 0:
      return float(price)
  except Exception:
    pass
  return fallback


trained_bundle = load_trained_params()
trained_tickers = trained_bundle.get("tickers", {})
available_tickers = sorted(
    set(DEFAULT_SECTOR_MAP.keys()) | set(trained_tickers.keys())
)

st.sidebar.header("Model & Stream Settings")
default_idx = (
    available_tickers.index("LEMONTREE.NS")
    if "LEMONTREE.NS" in available_tickers
    else 0
)
selected_ticker = st.sidebar.selectbox(
    "Select Equity Ticker", available_tickers, index=default_idx
)
custom_ticker = st.sidebar.text_input("Or Enter Custom NSE Ticker", "")
ticker = (
    custom_ticker.strip().upper() if custom_ticker.strip() else selected_ticker
)

cal = trained_tickers.get(ticker, {})
sector = cal.get("sector") or DEFAULT_SECTOR_MAP.get(ticker, "^NSEI")
is_calibrated = bool(cal)

refresh_sec = st.sidebar.slider("Live Poll Interval (seconds)", 5, 60, 15)
forecast_days = st.sidebar.slider(
    "Forecast Horizon (Trading Days)", 30, 252, 252
)
n_paths = st.sidebar.selectbox("Monte Carlo Paths", [1000, 2000, 3000], index=1)

st.sidebar.subheader("Signal Reaction Weights")
news_weight = st.sidebar.slider("News Sensitivity Multiplier", 0.0, 2.5, 1.0, 0.1)
macro_weight = st.sidebar.slider("Macro Sensitivity Multiplier", 0.0, 2.5, 1.0, 0.1)
manual_drift_shift = st.sidebar.slider(
    "Manual Drift Override (ann.)", -0.20, 0.20, 0.00, 0.01
)

st.title("Real-Time News, Macro & Regime-Switching Forecaster")
badge_txt = (
    f"Calibrated Model ({len(trained_tickers)} stocks trained)"
    if is_calibrated
    else "Live Dynamic Fallback Calibration"
)
st.caption(
    f"Equity: **{ticker}** | Benchmark: **{sector}** | Mode: **{badge_txt}**"
)

if "prev_spot" not in st.session_state:
  st.session_state.prev_spot = None
if "prev_median" not in st.session_state:
  st.session_state.prev_median = None


@st.fragment(run_every=f"{refresh_sec}s")
def live_forecast_panel():
  clean = load_calibration_data(ticker, sector)
  fallback_spot = float(clean["stock"].iloc[-1])
  spot = fetch_live_spot(ticker, fallback_spot)
  sec_spot = float(clean["sector"].iloc[-1])

  vol_1y = float(clean["stock_ret"].std() * np.sqrt(252))
  vol_10d = float(clean["stock_ret"].tail(10).std() * np.sqrt(252))
  vol_ratio = vol_10d / max(vol_1y, 1e-6)

  # Base parameters from trained model (or live fallback)
  base_norm_mu = float(cal.get("normal_mu_ann", 0.11))
  base_norm_vol = float(cal.get("normal_vol_ann", vol_1y * 0.85))
  base_stress_mu = float(cal.get("stress_mu_ann", -0.14))
  base_stress_vol = float(
      max(cal.get("stress_vol_ann", vol_1y * 1.35), vol_10d * 1.10)
  )
  p_stay_normal = float(cal.get("p_stay_normal", 0.95))
  p_stay_stress = float(cal.get("p_stay_stress", 0.85))
  sector_beta = float(
      cal.get(
          "sector_beta",
          np.cov(clean["stock_ret"], clean["sec_ret"])[0, 1]
          / np.cov(clean["stock_ret"], clean["sec_ret"])[1, 1],
      )
  )

  # Live Macro & News Signals
  macro = fetch_live_macro_signals()
  avg_news_sent, headlines = fetch_live_news_signals(ticker)

  macro_betas = cal.get(
      "macro_betas",
      {"vix_chg": -0.15, "usdinr_ret": -0.10, "crude_ret": -0.05, "us10y_ret": -0.05},
  )
  macro_drift_impact = macro_weight * (
      macro_betas.get("vix_chg", 0.0) * macro["vix"]["chg_5d"] * 12.0
      + macro_betas.get("usdinr_ret", 0.0) * macro["usdinr"]["chg_5d"] * 12.0
      + macro_betas.get("crude_ret", 0.0) * macro["crude"]["chg_5d"] * 12.0
      + macro_betas.get("us10y_ret", 0.0) * macro["us10y"]["chg_5d"] * 12.0
  )

  news_sens = float(cal.get("news_drift_sensitivity", 0.10))
  news_drift_impact = news_weight * news_sens * avg_news_sent

  total_drift_adj = float(
      np.clip(macro_drift_impact + news_drift_impact + manual_drift_shift, -0.35, 0.35)
  )
  adj_norm_mu = base_norm_mu + total_drift_adj
  adj_stress_mu = base_stress_mu + total_drift_adj * 0.75

  # Dynamic stress probability driven by VIX, Vol Ratio, and negative news
  vix_level = macro["vix"]["level"]
  vix_stress_boost = max((vix_level - 15.0) * 0.02, 0.0) if not np.isnan(vix_level) else 0.0
  news_stress_boost = max(-avg_news_sent * 0.25 * news_weight, 0.0)
  vol_stress_boost = max(vol_ratio - 1.0, 0.0) * 0.55
  base_stress_prob = float(cal.get("latest_smoothed_stress_prob", 0.20))

  stress_prob_init = float(
      np.clip(
          base_stress_prob + vix_stress_boost + news_stress_boost + vol_stress_boost,
          0.10,
          0.90,
      )
  )

  dt = 1 / 252
  t_horizon = forecast_days / 252
  sec_mu = float(clean["sec_ret"].mean() * 252) * 0.5
  sec_vol = float(clean["sec_ret"].std() * np.sqrt(252))

  sec_paths = np.array([
      GeometricBrownianMotion(
          sec_spot, sec_mu, sec_vol, dt, t_horizon
      ).simulated_path
      for _ in range(n_paths)
  ])

  paths = simulate_regime_switching_sector_paths(
      s0=spot,
      sector_paths=sec_paths,
      sector_beta=sector_beta,
      normal_mu=adj_norm_mu,
      normal_vol=base_norm_vol,
      stress_mu=adj_stress_mu,
      stress_vol=base_stress_vol,
      stress_prob_init=stress_prob_init,
      p_stay_normal=p_stay_normal,
      p_stay_stress=p_stay_stress,
      dt=dt,
      seed=int(time.time()) % 100000,
  )

  p10, p25, p50, p75, p90 = np.percentile(paths, [10, 25, 50, 75, 90], axis=0)
  med_end = float(p50[-1])

  spot_delta = (
      0.0
      if st.session_state.prev_spot is None
      else spot - st.session_state.prev_spot
  )
  med_delta = (
      0.0
      if st.session_state.prev_median is None
      else med_end - st.session_state.prev_median
  )
  st.session_state.prev_spot = spot
  st.session_state.prev_median = med_end

  # Top KPI Row
  c1, c2, c3, c4, c5, c6 = st.columns(6)
  c1.metric("Live Spot Price", f"₹{spot:,.2f}", f"{spot_delta:+.2f}")
  c2.metric(
      f"{forecast_days}d Median Target", f"₹{med_end:,.2f}", f"{med_delta:+.2f}"
  )
  c3.markdown(
      f"""
      <div style="line-height:1.25;">
        <div style="font-size:0.82rem; color:#9ca3af;">80% Range (10th–90th)</div>
        <div style="font-size:1.15rem; font-weight:600; margin-top:4px;">
          ₹{p10[-1]:,.0f} – ₹{p90[-1]:,.0f}
        </div>
      </div>
      """,
      unsafe_allow_html=True,
  )
  c4.metric(
      "Live News Sentiment",
      f"{avg_news_sent:+.2f}",
      f"Drift Impact: {news_drift_impact:+.1%}",
  )
  c5.metric(
      "Macro Drift Shift",
      f"{macro_drift_impact:+.1%}",
      f"VIX: {vix_level:.1f}" if not np.isnan(vix_level) else "VIX: N/A",
  )
  c6.metric(
      "Reactive Stress Prob",
      f"{stress_prob_init:.1%}",
      f"Sector Beta: {sector_beta:.2f}",
  )

  # Fan Chart
  days = np.arange(len(p50))
  fig = go.Figure()
  fig.add_trace(
      go.Scatter(
          x=np.concatenate([days, days[::-1]]),
          y=np.concatenate([p90, p10[::-1]]),
          fill="toself",
          fillcolor="rgba(148, 103, 189, 0.15)",
          line=dict(color="rgba(255,255,255,0)"),
          name="80% Cone (10th–90th)",
      )
  )
  fig.add_trace(
      go.Scatter(
          x=np.concatenate([days, days[::-1]]),
          y=np.concatenate([p75, p25[::-1]]),
          fill="toself",
          fillcolor="rgba(148, 103, 189, 0.28)",
          line=dict(color="rgba(255,255,255,0)"),
          name="50% Cone (25th–75th)",
      )
  )
  fig.add_trace(
      go.Scatter(
          x=days,
          y=p50,
          mode="lines",
          line=dict(color="#9467bd", width=2.5, dash="dash"),
          name=f"Median Projection (₹{med_end:,.2f})",
      )
  )
  fig.add_hline(
      y=spot,
      line_dash="dot",
      line_color="gray",
      annotation_text=f"Spot: ₹{spot:,.2f}",
  )
  fig.update_layout(
      height=430,
      margin=dict(l=20, r=20, t=30, b=20),
      xaxis_title="Trading Days Ahead",
      yaxis_title="Projected Share Price (₹)",
      hovermode="x unified",
  )
  st.plotly_chart(fig, width="stretch")

  # Bottom Split: Live Macro Drivers + Live News Feed
  col_left, col_right = st.columns([1, 2])
  with col_left:
    st.subheader("Live Macro Drivers (5D)")
    macro_rows = [
        {
            "Driver": "India VIX",
            "Level": f"{macro['vix']['level']:.2f}" if not np.isnan(macro["vix"]["level"]) else "N/A",
            "5D Move": f"{macro['vix']['pct_5d']:+.2f}%",
        },
        {
            "Driver": "USD / INR",
            "Level": f"₹{macro['usdinr']['level']:.2f}" if not np.isnan(macro["usdinr"]["level"]) else "N/A",
            "5D Move": f"{macro['usdinr']['pct_5d']:+.2f}%",
        },
        {
            "Driver": "Crude Oil (WTI)",
            "Level": f"${macro['crude']['level']:.2f}" if not np.isnan(macro["crude"]["level"]) else "N/A",
            "5D Move": f"{macro['crude']['pct_5d']:+.2f}%",
        },
        {
            "Driver": "US 10Y Yield",
            "Level": f"{macro['us10y']['level']:.2f}%" if not np.isnan(macro["us10y"]["level"]) else "N/A",
            "5D Move": f"{macro['us10y']['pct_5d']:+.2f}%",
        },
    ]
    st.dataframe(pd.DataFrame(macro_rows), hide_index=True, use_container_width=True)

  with col_right:
    st.subheader(f"Live News & Event Feed ({ticker})")
    if not headlines:
      st.info("No recent headlines returned right now; using neutral news prior.")
    else:
      for item in headlines[:6]:
        s = item["score"]
        tag = "🟢 BULLISH" if s >= 0.15 else ("🔴 BEARISH" if s <= -0.15 else "⚪ NEUTRAL")
        st.markdown(f"**{tag} (`{s:+.2f}`)** — {item['title']} *({item['source']})*")

  st.caption(
      f"Last synced & simulated at {time.strftime('%Y-%m-%d %H:%M:%S')}"
      f" (auto-refreshing every {refresh_sec}s)"
  )


live_forecast_panel()
