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
    page_title="Indian Equity Regime Studio",
    page_icon="📈",
    layout="wide",
)

st.markdown(
    """
    <style>
      .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.5rem;
      }
      .hero-banner {
        background: linear-gradient(125deg, rgba(30, 41, 59, 0.94) 0%, rgba(49, 46, 129, 0.48) 55%, rgba(15, 23, 42, 0.96) 100%);
        border: 1px solid rgba(139, 92, 246, 0.30);
        border-radius: 16px;
        padding: 20px 24px;
        margin-bottom: 16px;
        box-shadow: 0 12px 28px rgba(0, 0, 0, 0.28);
      }
      .hero-title {
        font-size: 1.8rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        color: #f8fafc;
        margin: 0;
      }
      .hero-sub {
        color: #cbd5e1;
        font-size: 0.94rem;
        margin-top: 6px;
        line-height: 1.5;
      }
      div.stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 100%);
        color: #ffffff;
        border: 1px solid rgba(167, 139, 250, 0.6);
        box-shadow: 0 6px 18px rgba(109, 40, 217, 0.35);
        font-weight: 600;
        border-radius: 10px;
      }
      div.stButton > button[kind="secondary"] {
        background: rgba(30, 41, 59, 0.72);
        color: #cbd5e1;
        border: 1px solid rgba(148, 163, 184, 0.22);
        border-radius: 10px;
        font-weight: 500;
      }
      .insight-card {
        background: linear-gradient(145deg, rgba(30, 41, 59, 0.80), rgba(15, 23, 42, 0.92));
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-left: 4px solid #8b5cf6;
        border-radius: 12px;
        padding: 14px 18px;
        margin-top: 10px;
        margin-bottom: 10px;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.24);
      }
      .insight-card.pos { border-left-color: #10b981; }
      .insight-card.neg { border-left-color: #f43f5e; }
      .insight-card.warn { border-left-color: #f59e0b; }
      .news-pill {
        background: rgba(30, 41, 59, 0.60);
        border: 1px solid rgba(148, 163, 184, 0.14);
        border-radius: 10px;
        padding: 10px 12px;
        margin-bottom: 8px;
      }
    </style>
    """,
    unsafe_allow_html=True,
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

PAGES = [
    "Home",
    "Stock Deep-Dive (Everything)",
    "OG Regime Studio",
    "Comparative Analysis",
]


@st.cache_data
def load_trained_params(path: str = "calibrated_params.json") -> dict:
  for candidate in [path, "calibrated_params (1).json"]:
    p = Path(candidate)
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


def simulate_regime_switching_paths(
    s0: float,
    sec_spot: float,
    sec_mu: float,
    sec_vol: float,
    sector_beta: float,
    normal_mu: float,
    normal_vol: float,
    stress_mu: float,
    stress_vol: float,
    stress_prob_init: float = 0.20,
    p_stay_normal: float = 0.95,
    p_stay_stress: float = 0.85,
    n_steps: int = 252,
    n_paths: int = 2000,
    dt: float = 1 / 252,
    seed: int = 42,
) -> np.ndarray:
  rng = np.random.default_rng(seed)
  z_sec = rng.normal(0.0, 1.0, size=(n_paths, n_steps + 1))
  sec_log_ret = np.zeros((n_paths, n_steps + 1))
  sec_log_ret[:, 1:] = (
      (sec_mu - 0.5 * sec_vol**2) * dt + sec_vol * np.sqrt(dt) * z_sec[:, 1:]
  )
  _ = sec_spot

  paths = np.zeros((n_paths, n_steps + 1))
  paths[:, 0] = s0
  regimes = (rng.random(n_paths) < stress_prob_init).astype(int)

  for t in range(1, n_steps + 1):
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
    paths[:, t] = paths[:, t - 1] * np.exp(step_ret)

  return paths


@st.cache_data(ttl=300)
def load_history_panel(ticker: str, sector: str) -> pd.DataFrame:
  try:
    stock_df = (
        yf.Ticker(ticker)
        .history(period="2y", timeout=8)[["Close", "Volume"]]
        .dropna()
    )
    sec_hist = (
        yf.Ticker(sector).history(period="2y", timeout=8)["Close"].dropna()
    )
    df = (
        stock_df.rename(columns={"Close": "stock", "Volume": "volume"})
        .join(sec_hist.to_frame("sector"), how="inner")
        .dropna()
    )
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df["stock_ret"] = np.log(df["stock"] / df["stock"].shift(1))
    df["sec_ret"] = np.log(df["sector"] / df["sector"].shift(1))
    cleaned = df.dropna()
    if not cleaned.empty:
      return cleaned
  except Exception:
    pass

  dates = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=260)
  base_s = 500.0 + np.cumsum(np.random.normal(0.0004, 0.012, size=len(dates)))
  base_m = 24000.0 + np.cumsum(np.random.normal(0.0003, 0.009, size=len(dates)))
  fallback = pd.DataFrame(
      {"stock": base_s, "volume": np.full(len(dates), 500000.0), "sector": base_m},
      index=dates,
  )
  fallback["stock_ret"] = np.log(fallback["stock"] / fallback["stock"].shift(1))
  fallback["sec_ret"] = np.log(fallback["sector"] / fallback["sector"].shift(1))
  return fallback.dropna()


@st.cache_data(ttl=120)
def load_weekly_intraday(ticker: str) -> pd.DataFrame:
  try:
    intra = (
        yf.Ticker(ticker)
        .history(period="7d", interval="15m", timeout=6)[["Close"]]
        .dropna()
    )
    if intra.empty:
      return pd.DataFrame(columns=["Close"])
    idx = pd.to_datetime(intra.index)
    if idx.tz is not None:
      idx = idx.tz_convert("Asia/Kolkata").tz_localize(None)
    else:
      idx = idx.tz_localize(None)
    out = pd.DataFrame({"Close": intra["Close"].values}, index=idx)
    return out.sort_index()
  except Exception:
    return pd.DataFrame(columns=["Close"])


@st.cache_data(ttl=600)
def fetch_stock_deep_fundamentals(ticker: str) -> dict:
  """Fetches overview metrics, dividend history, P&L (income statement), and Balance Sheet."""
  info = {}
  div_series = pd.Series(dtype=float)
  inc_df = pd.DataFrame()
  bs_df = pd.DataFrame()

  try:
    t_obj = yf.Ticker(ticker)
    try:
      info = t_obj.info or {}
    except Exception:
      info = {}
    try:
      divs = t_obj.dividends
      if divs is not None and not divs.empty:
        idx = pd.to_datetime(divs.index)
        if idx.tz is not None:
          idx = idx.tz_localize(None)
        div_series = pd.Series(divs.values.astype(float), index=idx).sort_index()
    except Exception:
      div_series = pd.Series(dtype=float)
    try:
      inc = t_obj.income_stmt
      if inc is not None and not inc.empty:
        inc_df = inc.copy()
    except Exception:
      inc_df = pd.DataFrame()
    try:
      bs = t_obj.balance_sheet
      if bs is not None and not bs.empty:
        bs_df = bs.copy()
    except Exception:
      bs_df = pd.DataFrame()
  except Exception:
    pass

  return {
      "info": info,
      "dividends": div_series,
      "income_stmt": inc_df,
      "balance_sheet": bs_df,
  }


def _extract_statement_rows(
    stmt: pd.DataFrame, row_candidates: list[str]
) -> pd.Series | None:
  if stmt is None or stmt.empty:
    return None
  lower_map = {str(idx).lower().strip(): idx for idx in stmt.index}
  for cand in row_candidates:
    c_low = cand.lower().strip()
    if c_low in lower_map:
      s = stmt.loc[lower_map[c_low]].dropna()
      if not s.empty:
        return s.iloc[::-1].astype(float)
  for idx_str, orig_idx in lower_map.items():
    for cand in row_candidates:
      if cand.lower().strip() in idx_str:
        s = stmt.loc[orig_idx].dropna()
        if not s.empty:
          return s.iloc[::-1].astype(float)
  return None


def build_24h_day_series(
    intra_df: pd.DataFrame, day_str: str, fallback_price: float
) -> pd.DataFrame:
  day_start = pd.Timestamp(f"{day_str} 00:00:00")
  day_end = pd.Timestamp(f"{day_str} 23:45:00")
  grid = pd.date_range(start=day_start, end=day_end, freq="15min")

  day_pts = intra_df[intra_df.index.strftime("%Y-%m-%d") == day_str]["Close"]
  prior_pts = intra_df[intra_df.index < day_start]["Close"]
  seed_val = (
      float(prior_pts.iloc[-1])
      if not prior_pts.empty
      else (float(day_pts.iloc[0]) if not day_pts.empty else fallback_price)
  )

  s = day_pts.reindex(grid)
  s.iloc[0] = float(day_pts.iloc[0]) if not day_pts.empty else seed_val
  s = s.ffill().bfill().fillna(seed_val)
  is_mkt = (grid.hour >= 9) & (
      (grid.hour < 15) | ((grid.hour == 15) & (grid.minute <= 30))
  )
  return pd.DataFrame(
      {"Close": s.values, "IsMarketSession": is_mkt}, index=grid
  )


def explain_day_movement(
    day_df: pd.DataFrame,
    macro: dict,
    avg_news_sent: float,
    headlines: list[dict],
    sector_beta: float,
) -> tuple[str, list[str]]:
  start_p = float(day_df["Close"].iloc[0])
  end_p = float(day_df["Close"].iloc[-1])
  high_p = float(day_df["Close"].max())
  low_p = float(day_df["Close"].min())
  chg_abs = end_p - start_p
  chg_pct = (chg_abs / max(start_p, 1e-6)) * 100.0
  rng_pct = ((high_p - low_p) / max(low_p, 1e-6)) * 100.0
  direction = (
      "upward"
      if chg_abs > 0.05
      else ("downward" if chg_abs < -0.05 else "flat/sideways")
  )

  reasons = []
  vix_pct = macro["vix"]["pct_5d"]
  usd_pct = macro["usdinr"]["pct_5d"]
  crude_pct = macro["crude"]["pct_5d"]
  sp_pct = macro["sp500"]["pct_5d"]

  if abs(vix_pct) >= 1.5:
    reasons.append(
        f"India VIX moved {vix_pct:+.1f}% (5D), shifting volatility and stress regime weight."
    )
  if abs(crude_pct) >= 1.5:
    reasons.append(
        f"WTI Crude moved {crude_pct:+.1f}% (5D), influencing cost & margin expectations."
    )
  if abs(usd_pct) >= 0.4:
    reasons.append(
        f"USD/INR shifted {usd_pct:+.2f}% (5D), affecting foreign/currency-sensitive flows."
    )
  if abs(sp_pct) >= 1.0:
    reasons.append(
        f"S&P 500 moved {sp_pct:+.1f}% (5D) alongside a {sector_beta:.2f} sector beta."
    )
  if abs(avg_news_sent) >= 0.12 and headlines:
    top_h = headlines[0]["title"]
    tone = "bullish" if avg_news_sent > 0 else "bearish"
    reasons.append(
        f'Live news sentiment is {tone} ({avg_news_sent:+.2f}), led by: "{top_h}".'
    )
  if not reasons:
    reasons.append(
        f"Intraday range was {rng_pct:.2f}% (₹{low_p:,.2f}–₹{high_p:,.2f}), driven mainly by sector beta ({sector_beta:.2f}) and regular liquidity."
    )

  summary = f"Net Move: **{chg_abs:+.2f} ({chg_pct:+.2f}%)** — predominantly **{direction}** (Range: ₹{low_p:,.2f} – ₹{high_p:,.2f})."
  return summary, reasons


def compute_past_2025_to_2026_audit(
    panel: pd.DataFrame,
    cal: dict,
    current_spot: float,
    cutoff_date: str = "2025-12-04",
) -> dict | None:
  pre = panel[panel.index <= cutoff_date]
  post = panel[panel.index > cutoff_date]
  if pre.empty or len(pre) < 60:
    return None

  as_of_dt = pre.index[-1]
  s0_past = float(pre["stock"].iloc[-1])
  sec0_past = float(pre["sector"].iloc[-1])
  n_steps_past = max(len(post), 252)

  vol_pre = float(pre["stock_ret"].std() * np.sqrt(252))
  sec_mu_pre = float(pre["sec_ret"].mean() * 252) * 0.5
  sec_vol_pre = float(pre["sec_ret"].std() * np.sqrt(252))

  realized_sec_ret = (
      float(post["sector"].iloc[-1] / max(sec0_past, 1e-6) - 1.0) * 100.0
      if not post.empty
      else 0.0
  )
  realized_stock_ret = (
      float(current_spot / max(s0_past, 1e-6) - 1.0) * 100.0
  )

  norm_mu = float(cal.get("normal_mu_ann", 0.11))
  norm_vol = float(cal.get("normal_vol_ann", vol_pre * 0.85))
  stress_mu = float(cal.get("stress_mu_ann", -0.14))
  stress_vol = float(cal.get("stress_vol_ann", vol_pre * 1.35))
  p_nn = float(cal.get("p_stay_normal", 0.95))
  p_ss = float(cal.get("p_stay_stress", 0.85))
  p_stress0 = float(cal.get("latest_smoothed_stress_prob", 0.20))
  beta = float(cal.get("sector_beta", 1.0))

  past_paths = simulate_regime_switching_paths(
      s0=s0_past,
      sec_spot=sec0_past,
      sec_mu=sec_mu_pre,
      sec_vol=sec_vol_pre,
      sector_beta=beta,
      normal_mu=norm_mu,
      normal_vol=norm_vol,
      stress_mu=stress_mu,
      stress_vol=stress_vol,
      stress_prob_init=p_stress0,
      p_stay_normal=p_nn,
      p_stay_stress=p_ss,
      n_steps=n_steps_past,
      n_paths=1500,
      seed=20251204,
  )

  p10, p50, p90 = np.percentile(past_paths, [10, 50, 90], axis=0)
  cmp_idx = min(len(post), len(p50) - 1) if len(post) > 0 else len(p50) - 1
  past_target_med = float(p50[cmp_idx])
  past_target_p10 = float(p10[cmp_idx])
  past_target_p90 = float(p90[cmp_idx])

  dev_abs = current_spot - past_target_med
  dev_pct = (dev_abs / max(past_target_med, 1e-6)) * 100.0
  in_cone = (past_target_p10 <= current_spot) and (
      current_spot <= past_target_p90
  )

  future_dates = pd.bdate_range(start=as_of_dt, periods=len(p50))
  return {
      "as_of_date": as_of_dt.strftime("%Y-%m-%d"),
      "past_spot": s0_past,
      "past_target_med": past_target_med,
      "past_target_p10": past_target_p10,
      "past_target_p90": past_target_p90,
      "dev_abs": dev_abs,
      "dev_pct": dev_pct,
      "in_cone": in_cone,
      "realized_stock_ret": realized_stock_ret,
      "realized_sec_ret": realized_sec_ret,
      "norm_mu": norm_mu,
      "beta": beta,
      "p_stress0": p_stress0,
      "dates": future_dates,
      "p10": p10,
      "p50": p50,
      "p90": p90,
  }


def compute_technical_state(clean: pd.DataFrame, spot: float) -> dict:
  closes = clean["stock"]
  delta = closes.diff()
  gain = delta.clip(lower=0).rolling(14).mean()
  loss = (-delta.clip(upper=0)).rolling(14).mean()
  rs = gain / loss.replace(0, np.nan)
  rsi_series = 100.0 - (100.0 / (1.0 + rs))
  rsi_14 = (
      float(rsi_series.iloc[-1]) if not np.isnan(rsi_series.iloc[-1]) else 50.0
  )

  sma_200 = float(closes.rolling(min(200, len(closes))).mean().iloc[-1])
  dma_200_gap = (spot / max(sma_200, 1e-6)) - 1.0

  vol_5d = float(clean["volume"].tail(5).mean())
  vol_60d = float(clean["volume"].tail(60).mean())
  vol_surge = vol_5d / max(vol_60d, 1.0)

  rsi_tilt = -((rsi_14 - 50.0) / 50.0) * 0.025
  trend_tilt = float(np.clip(dma_200_gap * 0.15, -0.025, 0.025))
  tech_drift_adj = float(np.clip(rsi_tilt + trend_tilt, -0.04, 0.04))

  return {
      "rsi_14": rsi_14,
      "sma_200": sma_200,
      "dma_200_gap": dma_200_gap,
      "vol_surge": vol_surge,
      "tech_drift_adj": tech_drift_adj,
  }


@st.cache_data(ttl=120)
def fetch_live_macro_signals() -> dict:
  macro_syms = {
      "vix": ("^INDIAVIX", "India VIX", ""),
      "usdinr": ("INR=X", "USD / INR", "₹"),
      "crude": ("CL=F", "WTI Crude Oil", "$"),
      "us10y": ("^TNX", "US 10Y Yield", ""),
      "gold": ("GC=F", "Gold Futures", "$"),
      "copper": ("HG=F", "Copper Futures", "$"),
      "dxy": ("DX-Y.NYB", "US Dollar Index", ""),
      "sp500": ("^GSPC", "S&P 500", ""),
  }
  out = {}
  for key, (sym, label, prefix) in macro_syms.items():
    try:
      hist = (
          yf.Ticker(sym).history(period="1mo", timeout=6)["Close"].dropna()
      )
      latest = float(hist.iloc[-1])
      prev = float(hist.iloc[-6]) if len(hist) >= 6 else float(hist.iloc[0])
      if key == "vix":
        chg = (latest - prev) / 100.0
      else:
        chg = float(np.log(latest / prev))
      pct_5d = ((latest / prev) - 1.0) * 100.0
      out[key] = {
          "label": label,
          "prefix": prefix,
          "level": latest,
          "chg_5d": chg,
          "pct_5d": pct_5d,
      }
    except Exception:
      out[key] = {
          "label": label,
          "prefix": prefix,
          "level": np.nan,
          "chg_5d": 0.0,
          "pct_5d": 0.0,
      }
  return out


@st.cache_data(ttl=120)
def fetch_live_news_signals(ticker: str) -> tuple[float, list[dict]]:
  sa = get_sentiment_analyzer()
  clean_name = ticker.replace(".NS", "")
  headlines = []

  try:
    for item in (yf.Ticker(ticker).news or [])[:10]:
      title = item.get("title") or item.get("content", {}).get("title", "")
      link = (
          item.get("link")
          or item.get("content", {}).get("canonicalUrl", {}).get("url", "")
      )
      if title:
        headlines.append((title.strip(), link, "Yahoo Finance"))
  except Exception:
    pass

  try:
    rss_url = f"https://news.google.com/rss/search?q={clean_name}+NSE+stock&hl=en-IN&gl=IN&ceid=IN:en"
    feed = feedparser.parse(rss_url)
    for entry in feed.entries[:10]:
      headlines.append(
          (entry.title.strip(), getattr(entry, "link", ""), "Google News")
      )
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
  return avg_sent, scored[:10]


def fetch_live_spot(ticker: str, fallback: float) -> float:
  try:
    info = yf.Ticker(ticker).fast_info
    price = info.get("lastPrice") or info.get("regularMarketPrice")
    if price is not None and float(price) > 0:
      return float(price)
  except Exception:
    pass
  return fallback


def run_comparative_analysis(
    tickers: list[str],
    trained_tickers: dict,
    macro: dict,
    horizon_days: int = 252,
    paths_count: int = 1200,
) -> dict:
  rows = []
  series_store = {}

  for idx, sym in enumerate(tickers):
    sec = trained_tickers.get(sym, {}).get("sector") or DEFAULT_SECTOR_MAP.get(
        sym, "^NSEI"
    )
    cal_sym = trained_tickers.get(sym, {})
    df = load_history_panel(sym, sec)
    spot_val = fetch_live_spot(sym, float(df["stock"].iloc[-1]))

    tail_1y = df["stock"].tail(252).copy()
    tail_1y.iloc[-1] = spot_val
    start_1y = float(tail_1y.iloc[0])
    ret_1y = ((spot_val / max(start_1y, 1e-6)) - 1.0) * 100.0
    ann_vol = float(df["stock_ret"].tail(252).std() * np.sqrt(252)) * 100.0
    tech_s = compute_technical_state(df, spot_val)
    avg_sent, _ = fetch_live_news_signals(sym)

    audit_sym = compute_past_2025_to_2026_audit(
        df, cal_sym, spot_val, cutoff_date="2025-12-04"
    )
    past_target = (
        round(float(audit_sym["past_target_med"]), 2)
        if audit_sym is not None
        else np.nan
    )
    past_dev_pct = (
        round(float(audit_sym["dev_pct"]), 2)
        if audit_sym is not None
        else np.nan
    )
    in_cone_str = (
        ("Yes" if audit_sym["in_cone"] else "No")
        if audit_sym is not None
        else "N/A"
    )

    norm_mu = float(cal_sym.get("normal_mu_ann", 0.11))
    norm_vol = float(
        cal_sym.get("normal_vol_ann", max(ann_vol / 100.0 * 0.85, 0.12))
    )
    stress_mu = float(cal_sym.get("stress_mu_ann", -0.14))
    stress_vol = float(
        cal_sym.get("stress_vol_ann", max(ann_vol / 100.0 * 1.35, 0.22))
    )
    beta = float(cal_sym.get("sector_beta", 1.0))
    p_stress0 = float(cal_sym.get("latest_smoothed_stress_prob", 0.20))

    vix_lvl = macro.get("vix", {}).get("level", np.nan)
    vix_boost = (
        max((vix_lvl - 15.0) * 0.02, 0.0) if not np.isnan(vix_lvl) else 0.0
    )
    news_boost = max(-avg_sent * 0.25, 0.0)
    stress_init = float(
        np.clip(p_stress0 + vix_boost + news_boost, 0.10, 0.90)
    )

    fund_tilt = float(
        cal_sym.get("fundamentals", {}).get("fundamental_drift_tilt", 0.0)
    )
    news_sens = float(cal_sym.get("news_drift_sensitivity", 0.10))
    drift_adj = float(
        np.clip(
            fund_tilt + tech_s["tech_drift_adj"] + news_sens * avg_sent,
            -0.35,
            0.35,
        )
    )

    sim = simulate_regime_switching_paths(
        s0=spot_val,
        sec_spot=float(df["sector"].iloc[-1]),
        sec_mu=float(df["sec_ret"].mean() * 252) * 0.5,
        sec_vol=float(df["sec_ret"].std() * np.sqrt(252)),
        sector_beta=beta,
        normal_mu=norm_mu + drift_adj,
        normal_vol=norm_vol,
        stress_mu=stress_mu + drift_adj * 0.75,
        stress_vol=stress_vol,
        stress_prob_init=stress_init,
        n_steps=horizon_days,
        n_paths=paths_count,
        seed=100 + idx * 37,
    )
    p10_f, med_fwd, p90_f = np.percentile(sim, [10, 50, 90], axis=0)
    fwd_dates = pd.bdate_range(start=tail_1y.index[-1], periods=len(med_fwd))
    fwd_pct = ((float(med_fwd[-1]) / max(spot_val, 1e-6)) - 1.0) * 100.0

    series_store[sym] = {
        "actual_1y": tail_1y,
        "indexed_1y": (tail_1y / max(start_1y, 1e-6)) * 100.0,
        "spot": spot_val,
        "audit": audit_sym,
        "fwd_dates": fwd_dates,
        "fwd_p10": p10_f,
        "fwd_p50": med_fwd,
        "fwd_p90": p90_f,
    }

    rows.append({
        "Ticker": sym,
        "Benchmark": sec,
        "Start 1Y (₹)": round(start_1y, 2),
        "Spot (₹)": round(spot_val, 2),
        "1Y Return (%)": round(ret_1y, 2),
        "1Y Ann. Vol (%)": round(ann_vol, 2),
        "14D RSI": round(tech_s["rsi_14"], 1),
        "News Sent": round(avg_sent, 2),
        "Dec 2025 Spot (₹)": (
            round(float(audit_sym["past_spot"]), 2)
            if audit_sym is not None
            else np.nan
        ),
        "Dec 2025 Target (₹)": past_target,
        "Past Dev (%)": past_dev_pct,
        "In 80% Cone": in_cone_str,
        "Realized Sec (%)": (
            round(float(audit_sym["realized_sec_ret"]), 2)
            if audit_sym is not None
            else 0.0
        ),
        "Sector Beta": round(beta, 2),
        "Stress Prob (%)": round(stress_init * 100.0, 1),
        f"{horizon_days}d Median (₹)": round(float(med_fwd[-1]), 2),
        f"{horizon_days}d Upside (%)": round(fwd_pct, 2),
        "80% Low (₹)": round(float(p10_f[-1]), 2),
        "80% High (₹)": round(float(p90_f[-1]), 2),
        "Drift Adj (%)": round(drift_adj * 100.0, 2),
    })

  return {
      "table": pd.DataFrame(rows),
      "series": series_store,
      "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
  }


trained_bundle = load_trained_params()
trained_tickers = trained_bundle.get("tickers", {})
available_tickers = sorted(
    set(DEFAULT_SECTOR_MAP.keys()) | set(trained_tickers.keys())
)

defaults = {
    "active_page": "Home",
    "prev_spot": None,
    "prev_median": None,
    "top_graph_mode": "Last Year vs. Present",
    "comp_tab": "Real Time Analysis",
    "comp_result": None,
    "w_news": 1.0,
    "w_macro": 1.0,
    "w_tech": 1.0,
    "w_shift": 0.0,
}
for k, v in defaults.items():
  if k not in st.session_state:
    st.session_state[k] = v

st.sidebar.header("Navigation & Model Settings")
page_choice = st.sidebar.radio(
    "Go to Page",
    PAGES,
    index=PAGES.index(st.session_state.active_page),
)
st.session_state.active_page = page_choice

default_idx = (
    available_tickers.index("DRREDDY.NS")
    if "DRREDDY.NS" in available_tickers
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
    "Next Year Forecast Horizon (Trading Days)", 30, 252, 252
)
n_paths = st.sidebar.selectbox("Monte Carlo Paths", [1000, 2000, 3000], index=1)

st.sidebar.subheader("Quick Scenario Presets")
p1, p2, p3 = st.sidebar.columns(3)
if p1.button("Bullish", width="stretch"):
  st.session_state.w_news = 1.4
  st.session_state.w_macro = 1.0
  st.session_state.w_tech = 1.3
  st.session_state.w_shift = 0.06
if p2.button("Stress", width="stretch"):
  st.session_state.w_news = 1.5
  st.session_state.w_macro = 1.6
  st.session_state.w_tech = 1.0
  st.session_state.w_shift = -0.08
if p3.button("Reset", width="stretch"):
  st.session_state.w_news = 1.0
  st.session_state.w_macro = 1.0
  st.session_state.w_tech = 1.0
  st.session_state.w_shift = 0.0

st.sidebar.subheader("Signal Reaction Weights")
news_weight = st.sidebar.slider(
    "News Sensitivity Multiplier", 0.0, 2.5, key="w_news", step=0.1
)
macro_weight = st.sidebar.slider(
    "Macro/Commodity Multiplier", 0.0, 2.5, key="w_macro", step=0.1
)
tech_fund_weight = st.sidebar.slider(
    "Fundamental & Tech Weight", 0.0, 2.5, key="w_tech", step=0.1
)
manual_drift_shift = st.sidebar.slider(
    "Manual Drift Override (ann.)", -0.20, 0.20, key="w_shift", step=0.01
)

badge_txt = (
    f"Calibrated ({len(trained_tickers)} stocks)"
    if is_calibrated
    else "Live Dynamic Calibration"
)
st.markdown(
    f"""
    <div class="hero-banner">
      <div class="hero-title">Indian Equity Regime Studio</div>
      <div class="hero-sub">
        Page: <b>{st.session_state.active_page}</b> &nbsp;•&nbsp; Active Ticker: <b>{ticker}</b> &nbsp;•&nbsp; Benchmark: <b>{sector}</b> &nbsp;•&nbsp; Model: <b>{badge_txt}</b>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

nav_cols = st.columns(len(PAGES))
for idx_p, p_name in enumerate(PAGES):
  if nav_cols[idx_p].button(
      p_name,
      width="stretch",
      type="primary" if st.session_state.active_page == p_name else "secondary",
      key=f"top_nav_{idx_p}",
  ):
    st.session_state.active_page = p_name
    st.rerun()


def render_home_page():
  st.markdown("### Purpose of This Application")
  st.markdown(
      """
      **Indian Equity Regime Studio** is built to help analyze NSE stocks beyond static price charts.
      It combines historical price action, regime-switching Monte Carlo simulations (normal vs. stress regimes),
      sector/macro factor betas, technical indicators, financial statements, and live headline sentiment into
      one interactive workspace.
      """
  )

  c1, c2, c3 = st.columns(3)
  with c1:
    st.markdown(
        """
        <div class="insight-card pos">
          <div style="font-weight:700; font-size:1.0rem; margin-bottom:6px;">1. Stock Deep-Dive (Everything)</div>
          <div style="color:#cbd5e1; font-size:0.9rem; line-height:1.5;">
            Inspect real-time spot &amp; price action alongside visual charts and tables for
            <b>P/E Ratio</b>, <b>Dividend Payout</b>, <b>Profit &amp; Loss (P&amp;L)</b>, and <b>Balance Sheet (B/S)</b>.
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
  with c2:
    st.markdown(
        """
        <div class="insight-card">
          <div style="font-weight:700; font-size:1.0rem; margin-bottom:6px;">2. OG Regime Studio</div>
          <div style="color:#cbd5e1; font-size:0.9rem; line-height:1.5;">
            Switch across <b>Real Life Data Only</b>, <b>Last Year vs. Present</b> prediction audits,
            and <b>Next Year Forecast</b> cones, plus a weekly/24-hour intraday inspector and live news feed.
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
  with c3:
    st.markdown(
        """
        <div class="insight-card warn">
          <div style="font-weight:700; font-size:1.0rem; margin-bottom:6px;">3. Comparative Analysis</div>
          <div style="color:#cbd5e1; font-size:0.9rem; line-height:1.5;">
            Compare <b>2 or more stocks</b> side-by-side across Real Time performance, Past Predictions,
            and Forward Forecasts with charts and tables below every graph.
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

  st.markdown("### About the Creator")
  st.markdown(
      """
      <div class="insight-card">
        <div style="font-weight:700; font-size:1.05rem; margin-bottom:6px;">Drishti Poddar</div>
        <div style="color:#cbd5e1; font-size:0.92rem; line-height:1.55;">
          Undergraduate student pursuing a <b>BBA in Finance and Marketing Analytics</b> at <b>Christ University, Bengaluru</b>.
          Created to bridge financial modeling, market analytics, and interactive Python dashboards for evaluating Indian equities.
        </div>
      </div>
      """,
      unsafe_allow_html=True,
  )


def render_stock_deep_dive_page():
  clean = load_history_panel(ticker, sector)
  fallback_spot = float(clean["stock"].iloc[-1])
  spot = fetch_live_spot(ticker, fallback_spot)
  fund_pack = fetch_stock_deep_fundamentals(ticker)
  info = fund_pack["info"]
  div_s = fund_pack["dividends"]
  inc_df = fund_pack["income_stmt"]
  bs_df = fund_pack["balance_sheet"]

  company_name = info.get("longName") or info.get("shortName") or ticker
  pe_val = info.get("trailingPE")
  fwd_pe_val = info.get("forwardPE")
  div_rate = info.get("dividendRate")
  payout_ratio = info.get("payoutRatio")
  div_yield = info.get("dividendYield")

  start_1y = float(clean["stock"].tail(252).iloc[0])
  ret_1y = ((spot / max(start_1y, 1e-6)) - 1.0) * 100.0

  m1, m2, m3, m4, m5 = st.columns(5)
  m1.metric("Spot Price", f"₹{spot:,.2f}", f"{ret_1y:+.2f}% (1Y)")
  m2.metric(
      "Trailing P/E",
      f"{float(pe_val):.2f}x" if pe_val is not None else "N/A",
      f"Fwd P/E: {float(fwd_pe_val):.2f}x"
      if fwd_pe_val is not None
      else "Fwd P/E: N/A",
  )
  m3.metric(
      "Annual Dividend / Share",
      f"₹{float(div_rate):.2f}" if div_rate is not None else "N/A",
      f"Yield: {float(div_yield)*100:.2f}%"
      if div_yield is not None
      else "Yield: N/A",
  )
  m4.metric(
      "Dividend Payout Ratio",
      f"{float(payout_ratio)*100:.1f}%"
      if payout_ratio is not None
      else "N/A",
      "Share of earnings paid",
  )
  m5.metric("Company", company_name[:26], f"Sector: {sector}")

  st.markdown("#### 1. Real-Time & Historical Price Movement")
  price_fig = go.Figure()
  price_fig.add_trace(
      go.Scatter(
          x=clean.index,
          y=clean["stock"],
          mode="lines",
          line=dict(color="#38bdf8", width=2.4),
          name=f"{ticker} Close (₹)",
      )
  )
  price_fig.add_hline(
      y=spot,
      line=dict(color="#34d399", width=1.4, dash="dash"),
      annotation_text=f"Live Spot: ₹{spot:,.2f}",
      annotation_position="top left",
      annotation_font=dict(color="#34d399", size=11),
  )
  price_fig.update_layout(
      height=340,
      paper_bgcolor="rgba(0,0,0,0)",
      plot_bgcolor="rgba(17, 24, 39, 0.45)",
      font=dict(color="#e5e7eb", size=12),
      margin=dict(l=15, r=15, t=30, b=15),
      yaxis=dict(title="Price (₹)", gridcolor="rgba(148, 163, 184, 0.12)"),
      xaxis=dict(gridcolor="rgba(148, 163, 184, 0.12)"),
      hovermode="x unified",
  )
  st.plotly_chart(price_fig, width="stretch")

  st.markdown("#### 2. P/E Valuation & Dividend Payout")
  pe_col, div_col = st.columns(2)

  with pe_col:
    pe_fig = go.Figure()
    pe_labels = []
    pe_vals = []
    if pe_val is not None:
      pe_labels.append("Trailing P/E")
      pe_vals.append(float(pe_val))
    if fwd_pe_val is not None:
      pe_labels.append("Forward P/E")
      pe_vals.append(float(fwd_pe_val))
    if not pe_vals:
      pe_labels = ["Trailing P/E (Est.)"]
      pe_vals = [22.0]
    pe_fig.add_trace(
        go.Bar(
            x=pe_labels,
            y=pe_vals,
            marker_color=["#8b5cf6", "#38bdf8"][: len(pe_vals)],
            text=[f"{v:.2f}x" for v in pe_vals],
            textposition="outside",
        )
    )
    pe_fig.update_layout(
        height=290,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(17, 24, 39, 0.45)",
        font=dict(color="#e5e7eb", size=12),
        margin=dict(l=15, r=15, t=30, b=15),
        yaxis=dict(
            title="P/E Multiple (x)",
            gridcolor="rgba(148, 163, 184, 0.12)",
        ),
    )
    st.plotly_chart(pe_fig, width="stretch")
    st.dataframe(
        pd.DataFrame({
            "Valuation Metric": ["Trailing P/E", "Forward P/E", "Price/Book"],
            "Value": [
                f"{float(pe_val):.2f}x" if pe_val is not None else "N/A",
                f"{float(fwd_pe_val):.2f}x" if fwd_pe_val is not None else "N/A",
                f"{float(info['priceToBook']):.2f}x"
                if info.get("priceToBook") is not None
                else "N/A",
            ],
        }),
        hide_index=True,
        width="stretch",
    )

  with div_col:
    div_fig = go.Figure()
    if not div_s.empty:
      yr_divs = div_s.groupby(div_s.index.year).sum().tail(8)
      div_fig.add_trace(
          go.Bar(
              x=[str(y) for y in yr_divs.index],
              y=yr_divs.values,
              marker_color="#34d399",
              text=[f"₹{v:.2f}" for v in yr_divs.values],
              textposition="outside",
              name="Annual Dividend / Share (₹)",
          )
      )
      div_table = pd.DataFrame({
          "Year": [str(y) for y in yr_divs.index],
          "Total Dividend / Share (₹)": [round(float(v), 2) for v in yr_divs.values],
      })
    else:
      p_val = (
          float(payout_ratio) * 100.0 if payout_ratio is not None else 0.0
      )
      div_fig.add_trace(
          go.Bar(
              x=["Payout Ratio (%)", "Retained Earnings (%)"],
              y=[p_val, max(100.0 - p_val, 0.0)],
              marker_color=["#34d399", "#64748b"],
          )
      )
      div_table = pd.DataFrame({
          "Dividend Metric": ["Payout Ratio (%)", "Dividend Yield (%)"],
          "Value": [
              f"{p_val:.1f}%",
              f"{float(div_yield)*100:.2f}%"
              if div_yield is not None
              else "N/A",
          ],
      })
    div_fig.update_layout(
        height=290,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(17, 24, 39, 0.45)",
        font=dict(color="#e5e7eb", size=12),
        margin=dict(l=15, r=15, t=30, b=15),
        yaxis=dict(
            title="Dividend (₹) / Share",
            gridcolor="rgba(148, 163, 184, 0.12)",
        ),
    )
    st.plotly_chart(div_fig, width="stretch")
    st.dataframe(div_table, hide_index=True, width="stretch")

  st.markdown("#### 3. Profit & Loss (Income Statement)")
  rev_s = _extract_statement_rows(
      inc_df, ["Total Revenue", "Operating Revenue", "Revenue"]
  )
  ni_s = _extract_statement_rows(
      inc_df, ["Net Income", "Net Income Common Stockholders"]
  )
  pl_fig = go.Figure()
  if rev_s is not None and not rev_s.empty:
    pl_fig.add_trace(
        go.Bar(
            x=[str(d)[:10] for d in rev_s.index],
            y=rev_s.values / 1e7,
            name="Revenue (₹ Cr)",
            marker_color="#38bdf8",
        )
    )
  if ni_s is not None and not ni_s.empty:
    pl_fig.add_trace(
        go.Bar(
            x=[str(d)[:10] for d in ni_s.index],
            y=ni_s.values / 1e7,
            name="Net Income (₹ Cr)",
            marker_color="#a78bfa",
        )
    )
  if not pl_fig.data:
    st.info("Profit & Loss statement data is currently unavailable for this ticker.")
  else:
    pl_fig.update_layout(
        barmode="group",
        height=310,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(17, 24, 39, 0.45)",
        font=dict(color="#e5e7eb", size=12),
        margin=dict(l=15, r=15, t=30, b=15),
        yaxis=dict(title="Amount (₹ Crores)", gridcolor="rgba(148, 163, 184, 0.12)"),
        hovermode="x unified",
    )
    st.plotly_chart(pl_fig, width="stretch")
    pl_disp = inc_df.iloc[:12, :4].copy()
    pl_disp.columns = [str(c)[:10] for c in pl_disp.columns]
    st.dataframe(pl_disp, width="stretch")

  st.markdown("#### 4. Balance Sheet (Assets, Liabilities & Equity)")
  assets_s = _extract_statement_rows(bs_df, ["Total Assets"])
  liab_s = _extract_statement_rows(
      bs_df,
      [
          "Total Liabilities Net Minority Interest",
          "Total Liabilities",
          "Current Liabilities",
      ],
  )
  eq_s = _extract_statement_rows(
      bs_df,
      [
          "Stockholders Equity",
          "Total Equity Gross Minority Interest",
          "Common Stock Equity",
      ],
  )
  bs_fig = go.Figure()
  if assets_s is not None and not assets_s.empty:
    bs_fig.add_trace(
        go.Bar(
            x=[str(d)[:10] for d in assets_s.index],
            y=assets_s.values / 1e7,
            name="Total Assets (₹ Cr)",
            marker_color="#10b981",
        )
    )
  if liab_s is not None and not liab_s.empty:
    bs_fig.add_trace(
        go.Bar(
            x=[str(d)[:10] for d in liab_s.index],
            y=liab_s.values / 1e7,
            name="Total Liabilities (₹ Cr)",
            marker_color="#f43f5e",
        )
    )
  if eq_s is not None and not eq_s.empty:
    bs_fig.add_trace(
        go.Bar(
            x=[str(d)[:10] for d in eq_s.index],
            y=eq_s.values / 1e7,
            name="Shareholders' Equity (₹ Cr)",
            marker_color="#f59e0b",
        )
    )
  if not bs_fig.data:
    st.info("Balance Sheet data is currently unavailable for this ticker.")
  else:
    bs_fig.update_layout(
        barmode="group",
        height=310,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(17, 24, 39, 0.45)",
        font=dict(color="#e5e7eb", size=12),
        margin=dict(l=15, r=15, t=30, b=15),
        yaxis=dict(title="Amount (₹ Crores)", gridcolor="rgba(148, 163, 184, 0.12)"),
        hovermode="x unified",
    )
    st.plotly_chart(bs_fig, width="stretch")
    bs_disp = bs_df.iloc[:12, :4].copy()
    bs_disp.columns = [str(c)[:10] for c in bs_disp.columns]
    st.dataframe(bs_disp, width="stretch")


@st.fragment(run_every=f"{refresh_sec}s")
def render_og_regime_studio_page():
  clean = load_history_panel(ticker, sector)
  fallback_spot = float(clean["stock"].iloc[-1])
  spot = fetch_live_spot(ticker, fallback_spot)
  sec_spot = float(clean["sector"].iloc[-1])

  vol_1y = float(clean["stock_ret"].std() * np.sqrt(252))
  vol_10d = float(clean["stock_ret"].tail(10).std() * np.sqrt(252))
  vol_ratio = vol_10d / max(vol_1y, 1e-6)

  tech = compute_technical_state(clean, spot)
  fund = cal.get("fundamentals", {})
  fund_tilt = float(fund.get("fundamental_drift_tilt", 0.0))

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

  macro = fetch_live_macro_signals()
  avg_news_sent, headlines = fetch_live_news_signals(ticker)

  macro_betas = cal.get(
      "macro_betas",
      {
          "vix_chg": -0.15,
          "usdinr_ret": -0.10,
          "crude_ret": -0.05,
          "us10y_ret": -0.05,
          "gold_ret": 0.0,
          "copper_ret": 0.0,
          "dxy_ret": -0.05,
          "sp500_ret": 0.08,
      },
  )
  beta_key_map = {
      "vix": "vix_chg",
      "usdinr": "usdinr_ret",
      "crude": "crude_ret",
      "us10y": "us10y_ret",
      "gold": "gold_ret",
      "copper": "copper_ret",
      "dxy": "dxy_ret",
      "sp500": "sp500_ret",
  }
  macro_drift_impact = macro_weight * sum(
      macro_betas.get(b_key, 0.0) * macro[m_key]["chg_5d"] * 12.0
      for m_key, b_key in beta_key_map.items()
  )

  news_sens = float(cal.get("news_drift_sensitivity", 0.10))
  news_drift_impact = news_weight * news_sens * avg_news_sent
  fund_tech_impact = tech_fund_weight * (fund_tilt + tech["tech_drift_adj"])

  total_drift_adj = float(
      np.clip(
          macro_drift_impact
          + news_drift_impact
          + fund_tech_impact
          + manual_drift_shift,
          -0.40,
          0.40,
      )
  )
  adj_norm_mu = base_norm_mu + total_drift_adj
  adj_stress_mu = base_stress_mu + total_drift_adj * 0.75

  vix_level = macro["vix"]["level"]
  vix_stress_boost = (
      max((vix_level - 15.0) * 0.02, 0.0) if not np.isnan(vix_level) else 0.0
  )
  news_stress_boost = max(-avg_news_sent * 0.25 * news_weight, 0.0)
  vol_stress_boost = max(vol_ratio - 1.0, 0.0) * 0.55
  base_stress_prob = float(cal.get("latest_smoothed_stress_prob", 0.20))

  stress_prob_init = float(
      np.clip(
          base_stress_prob
          + vix_stress_boost
          + news_stress_boost
          + vol_stress_boost,
          0.10,
          0.90,
      )
  )

  dt = 1 / 252
  sec_mu = float(clean["sec_ret"].mean() * 252) * 0.5
  sec_vol = float(clean["sec_ret"].std() * np.sqrt(252))

  fwd_paths = simulate_regime_switching_paths(
      s0=spot,
      sec_spot=sec_spot,
      sec_mu=sec_mu,
      sec_vol=sec_vol,
      sector_beta=sector_beta,
      normal_mu=adj_norm_mu,
      normal_vol=base_norm_vol,
      stress_mu=adj_stress_mu,
      stress_vol=base_stress_vol,
      stress_prob_init=stress_prob_init,
      p_stay_normal=p_stay_normal,
      p_stay_stress=p_stay_stress,
      n_steps=forecast_days,
      n_paths=n_paths,
      dt=dt,
      seed=int(time.time()) % 100000,
  )

  p10, p25, p50, p75, p90 = np.percentile(fwd_paths, [10, 25, 50, 75, 90], axis=0)
  med_next_yr = float(p50[-1])
  next_yr_pct = ((med_next_yr - spot) / max(spot, 1e-6)) * 100.0

  audit = compute_past_2025_to_2026_audit(
      clean, cal, spot, cutoff_date="2025-12-04"
  )

  spot_delta = (
      0.0
      if st.session_state.prev_spot is None
      else spot - st.session_state.prev_spot
  )
  med_delta = (
      0.0
      if st.session_state.prev_median is None
      else med_next_yr - st.session_state.prev_median
  )
  st.session_state.prev_spot = spot
  st.session_state.prev_median = med_next_yr

  c1, c2, c3, c4, c5, c6 = st.columns(6)
  c1.metric("Current Spot", f"₹{spot:,.2f}", f"{spot_delta:+.2f}")
  if audit is not None:
    c2.metric(
        "Dec 2025 Past Target",
        f"₹{audit['past_target_med']:,.2f}",
        f"From ₹{audit['past_spot']:,.0f}",
    )
    c3.metric(
        "Past Deviation",
        f"{audit['dev_pct']:+.1f}%",
        f"₹{audit['dev_abs']:+,.2f} ({'In Cone' if audit['in_cone'] else 'Outside'})",
    )
  else:
    c2.metric("Dec 2025 Past Target", "N/A", "")
    c3.metric("Past Deviation", "N/A", "")

  c4.metric(
      f"Next Year ({forecast_days}d)",
      f"₹{med_next_yr:,.2f}",
      f"{next_yr_pct:+.1f}% ({med_delta:+.2f})",
  )
  c5.markdown(
      f"""
      <div style="line-height:1.25;">
        <div style="font-size:0.82rem; color:#9ca3af;">Next Year 80% Range</div>
        <div style="font-size:1.15rem; font-weight:600; margin-top:4px;">
          ₹{p10[-1]:,.0f} – ₹{p90[-1]:,.0f}
        </div>
      </div>
      """,
      unsafe_allow_html=True,
  )
  c6.metric(
      "Reactive Stress Prob",
      f"{stress_prob_init:.1%}",
      f"News: {avg_news_sent:+.2f}",
  )

  st.markdown("#### 3-Tab Regime View")
  b1, b2, b3 = st.columns(3)
  if b1.button(
      "Real Life Data Only",
      width="stretch",
      type="primary"
      if st.session_state.top_graph_mode == "Real Life Data Only"
      else "secondary",
  ):
    st.session_state.top_graph_mode = "Real Life Data Only"
  if b2.button(
      "Last Year vs. Present",
      width="stretch",
      type="primary"
      if st.session_state.top_graph_mode == "Last Year vs. Present"
      else "secondary",
  ):
    st.session_state.top_graph_mode = "Last Year vs. Present"
  if b3.button(
      "Next Year Forecast",
      width="stretch",
      type="primary"
      if st.session_state.top_graph_mode == "Next Year Forecast"
      else "secondary",
  ):
    st.session_state.top_graph_mode = "Next Year Forecast"

  mode = st.session_state.top_graph_mode
  hist_tail = clean.tail(360)
  last_hist_dt = hist_tail.index[-1]
  fwd_dates = pd.bdate_range(start=last_hist_dt, periods=len(p50))

  fig = go.Figure()
  if mode == "Real Life Data Only":
    fig.add_trace(
        go.Scatter(
            x=hist_tail.index,
            y=hist_tail["stock"],
            mode="lines",
            line=dict(color="#38bdf8", width=2.4),
            name="Actual Price",
        )
    )
    x_title = "Historical Trading Dates (Real Life Price Action)"
  elif mode == "Last Year vs. Present":
    if audit is not None:
      fig.add_trace(
          go.Scatter(
              x=np.concatenate([audit["dates"], audit["dates"][::-1]]),
              y=np.concatenate([audit["p90"], audit["p10"][::-1]]),
              fill="toself",
              fillcolor="rgba(245, 158, 11, 0.14)",
              line=dict(color="rgba(0,0,0,0)"),
              hoverinfo="skip",
              name="Dec 2025 Past 80% Cone",
          )
      )
      fig.add_trace(
          go.Scatter(
              x=audit["dates"],
              y=audit["p50"],
              mode="lines",
              line=dict(color="#f59e0b", width=2.2, dash="dot"),
              name=f"Dec 2025 Target (₹{audit['past_target_med']:,.2f})",
          )
      )
    fig.add_trace(
        go.Scatter(
            x=hist_tail.index,
            y=hist_tail["stock"],
            mode="lines",
            line=dict(color="#38bdf8", width=2.4),
            name="Actual Price Till Present",
        )
    )
    x_title = "Last Year Prediction (Dec 2025) vs. Actual Movement Till Present"
  else:
    fig.add_trace(
        go.Scatter(
            x=np.concatenate([fwd_dates, fwd_dates[::-1]]),
            y=np.concatenate([p90, p10[::-1]]),
            fill="toself",
            fillcolor="rgba(139, 92, 246, 0.16)",
            line=dict(color="rgba(0,0,0,0)"),
            hoverinfo="skip",
            name="Next Year 80% Cone",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=np.concatenate([fwd_dates, fwd_dates[::-1]]),
            y=np.concatenate([p75, p25[::-1]]),
            fill="toself",
            fillcolor="rgba(139, 92, 246, 0.28)",
            line=dict(color="rgba(0,0,0,0)"),
            hoverinfo="skip",
            name="Next Year 50% Cone",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=fwd_dates,
            y=p50,
            mode="lines",
            line=dict(color="#a78bfa", width=2.6, dash="dash"),
            name=f"Next Year Median (₹{med_next_yr:,.2f})",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=hist_tail.tail(60).index,
            y=hist_tail.tail(60)["stock"],
            mode="lines",
            line=dict(color="#38bdf8", width=2.2),
            name="Recent Actual Price",
        )
    )
    x_title = f"Recent Price -> {forecast_days}-Day Forward Forecast"

  fig.add_hline(
      y=spot,
      line=dict(color="#34d399", width=1.4, dash="dash"),
      annotation_text=f"Spot: ₹{spot:,.2f}",
      annotation_position="top left",
      annotation_font=dict(color="#34d399", size=11),
  )
  fig.add_trace(
      go.Scatter(
          x=[last_hist_dt],
          y=[spot],
          mode="markers",
          marker=dict(
              color="#34d399", size=10, line=dict(color="#064e3b", width=2)
          ),
          name=f"Spot (₹{spot:,.2f})",
      )
  )

  fig.update_layout(
      height=420,
      paper_bgcolor="rgba(0,0,0,0)",
      plot_bgcolor="rgba(17, 24, 39, 0.45)",
      font=dict(color="#e5e7eb", size=12),
      margin=dict(l=15, r=15, t=42, b=15),
      xaxis=dict(
          title=x_title,
          showgrid=True,
          gridcolor="rgba(148, 163, 184, 0.12)",
          zeroline=False,
      ),
      yaxis=dict(
          title="Share Price (₹)",
          showgrid=True,
          gridcolor="rgba(148, 163, 184, 0.12)",
          zeroline=False,
      ),
      legend=dict(
          orientation="h",
          yanchor="bottom",
          y=1.02,
          xanchor="left",
          x=0,
          bgcolor="rgba(0,0,0,0)",
          font=dict(size=11),
      ),
      hovermode="x unified",
  )
  st.plotly_chart(fig, width="stretch")

  if mode == "Last Year vs. Present" and audit is not None:
    abs_dev = abs(audit["dev_pct"])
    if audit["in_cone"] and abs_dev <= 8.0:
      verdict, card_cls = "Accurate Prediction", "pos"
    elif audit["dev_pct"] > 8.0:
      verdict, card_cls = "Outperformed Past Target", "pos"
    elif audit["dev_pct"] < -8.0:
      verdict, card_cls = "Underperformed Past Target (Miss)", "neg"
    else:
      verdict, card_cls = "Mildly Deviated Within Cone", "warn"

    cone_status = (
        "inside the 80% uncertainty cone"
        if audit["in_cone"]
        else "outside the 80% uncertainty cone"
    )
    st.markdown(
        f"""
        <div class="insight-card {card_cls}">
          <div style="font-size:1.02rem; font-weight:700; margin-bottom:6px;">
            Dec 2025 -> Present Audit: {verdict} ({audit['dev_pct']:+.1f}% vs. ₹{audit['past_target_med']:,.2f} target)
          </div>
          <div style="font-size:0.9rem; color:#cbd5e1; line-height:1.5;">
            Actual spot (<b>₹{spot:,.2f}</b>) finished <b>{cone_status}</b> (10th–90th: ₹{audit['past_target_p10']:,.0f} – ₹{audit['past_target_p90']:,.0f}).
            Over the window, {ticker} returned <b>{audit['realized_stock_ret']:+.1f}%</b> while its benchmark ({sector}) moved <b>{audit['realized_sec_ret']:+.1f}%</b>
            against a pre-period normal drift of <b>{audit['norm_mu']:+.1%}</b>, sector beta of <b>{audit['beta']:.2f}</b>, and initial stress probability of <b>{audit['p_stress0']:.0%}</b>.
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
  elif mode == "Next Year Forecast":
    outlook_label = (
        "Positive / Bullish Projection"
        if next_yr_pct >= 3.0
        else (
            "Negative / Bearish Projection"
            if next_yr_pct <= -3.0
            else "Neutral / Sideways Projection"
        )
    )
    card_cls = (
        "pos"
        if next_yr_pct >= 3.0
        else ("neg" if next_yr_pct <= -3.0 else "warn")
    )
    drivers_txt = (
        f"Base normal drift is <b>{base_norm_mu:+.1%}</b> vs. stress drift <b>{base_stress_mu:+.1%}</b> "
        f"with reactive stress probability at <b>{stress_prob_init:.1%}</b>. "
        f"Combined signal adjustment is <b>{total_drift_adj:+.1%}</b> "
        f"(Macro/Commodity: <b>{macro_drift_impact:+.1%}</b>, News sentiment <b>{avg_news_sent:+.2f}</b> -> <b>{news_drift_impact:+.1%}</b>, "
        f"Fundamentals & 14D RSI/200-DMA: <b>{fund_tech_impact:+.1%}</b>, Manual override: <b>{manual_drift_shift:+.1%}</b>)."
    )
    st.markdown(
        f"""
        <div class="insight-card {card_cls}">
          <div style="font-size:1.02rem; font-weight:700; margin-bottom:6px;">
            Next Year Outlook ({forecast_days}d): {outlook_label} ({next_yr_pct:+.1f}% to ₹{med_next_yr:,.2f})
          </div>
          <div style="font-size:0.9rem; color:#cbd5e1; line-height:1.5;">{drivers_txt}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

  st.markdown("---")
  st.subheader(f"Weekly Movement & 24-Hour Day Inspector ({ticker})")

  intra = load_weekly_intraday(ticker)
  if not intra.empty:
    available_days = sorted(
        intra.index.strftime("%Y-%m-%d").unique(), reverse=True
    )
    zoom_options = ["Full Week (All Days)"] + available_days
    zoom_choice = st.selectbox(
        "Zoom Scope (Select a day for full 24h view + movement drivers)",
        zoom_options,
        index=0,
    )

    if zoom_choice == "Full Week (All Days)":
      sub_df = intra.copy()
      y_lo = float(sub_df["Close"].min()) * 0.995
      y_hi = float(sub_df["Close"].max()) * 1.005
      w_fig = go.Figure()
      w_fig.add_trace(
          go.Scatter(
              x=sub_df.index,
              y=sub_df["Close"],
              mode="lines+markers",
              line=dict(color="#34d399", width=2.2),
              marker=dict(size=4),
              fill="tozeroy",
              fillcolor="rgba(52, 211, 153, 0.10)",
              name=f"{ticker} Weekly Price",
          )
      )
      w_fig.update_layout(
          height=240,
          paper_bgcolor="rgba(0,0,0,0)",
          plot_bgcolor="rgba(17, 24, 39, 0.45)",
          font=dict(color="#e5e7eb", size=11),
          margin=dict(l=15, r=15, t=25, b=15),
          xaxis=dict(
              title=(
                  "Full Week Timeline (Pick a single day above to zoom into 24"
                  " hours)"
              ),
              showgrid=True,
              gridcolor="rgba(148, 163, 184, 0.12)",
          ),
          yaxis=dict(
              range=[y_lo, y_hi],
              title="Price (₹)",
              showgrid=True,
              gridcolor="rgba(148, 163, 184, 0.12)",
          ),
          hovermode="x unified",
      )
      st.plotly_chart(w_fig, width="stretch")
    else:
      day_24h = build_24h_day_series(intra, zoom_choice, spot)
      y_lo = float(day_24h["Close"].min()) * 0.996
      y_hi = float(day_24h["Close"].max()) * 1.004
      d_fig = go.Figure()
      d_fig.add_trace(
          go.Scatter(
              x=day_24h.index,
              y=day_24h["Close"],
              mode="lines+markers",
              line=dict(color="#34d399", width=2.3),
              marker=dict(size=4),
              fill="tozeroy",
              fillcolor="rgba(52, 211, 153, 0.12)",
              name=f"{ticker} 24h ({zoom_choice})",
          )
      )
      d_fig.update_layout(
          height=250,
          paper_bgcolor="rgba(0,0,0,0)",
          plot_bgcolor="rgba(17, 24, 39, 0.45)",
          font=dict(color="#e5e7eb", size=11),
          margin=dict(l=15, r=15, t=25, b=15),
          xaxis=dict(
              title=(
                  f"Full 24-Hour Window on {zoom_choice} (00:00 – 23:45 IST)"
              ),
              tickformat="%H:%M",
              showgrid=True,
              gridcolor="rgba(148, 163, 184, 0.12)",
          ),
          yaxis=dict(
              range=[y_lo, y_hi],
              title="Price (₹)",
              showgrid=True,
              gridcolor="rgba(148, 163, 184, 0.12)",
          ),
          hovermode="x unified",
      )
      st.plotly_chart(d_fig, width="stretch")

      summary_txt, reason_bullets = explain_day_movement(
          day_24h, macro, avg_news_sent, headlines, sector_beta
      )
      st.markdown(f"**Movement Driver Analysis ({zoom_choice}):** {summary_txt}")
      for r in reason_bullets:
        st.markdown(f"* {r}")
  else:
    st.info(
        "Intraday series is temporarily unavailable; check back during market"
        " polling."
    )

  st.markdown("---")
  col_left, col_mid, col_right = st.columns([1.0, 1.1, 1.5])

  with col_left:
    st.subheader("Fundamentals & Technicals")
    ft_rows = [
        {"Metric": "14D RSI", "Value": f"{tech['rsi_14']:.1f}"},
        {"Metric": "vs 200-DMA", "Value": f"{tech['dma_200_gap']:+.1%}"},
        {"Metric": "5D / 60D Volume", "Value": f"{tech['vol_surge']:.2f}x"},
        {
            "Metric": "ROE",
            "Value": (
                f"{fund['roe']:.1%}" if fund.get("roe") is not None else "N/A"
            ),
        },
        {
            "Metric": "Profit Margin",
            "Value": (
                f"{fund['profit_margin']:.1%}"
                if fund.get("profit_margin") is not None
                else "N/A"
            ),
        },
        {
            "Metric": "Trailing P/E",
            "Value": (
                f"{fund['trailing_pe']:.1f}x"
                if fund.get("trailing_pe") is not None
                else "N/A"
            ),
        },
        {
            "Metric": "Debt / Equity",
            "Value": (
                f"{fund['debt_to_equity']:.1f}"
                if fund.get("debt_to_equity") is not None
                else "N/A"
            ),
        },
    ]
    st.dataframe(pd.DataFrame(ft_rows), hide_index=True, width="stretch")

  with col_mid:
    st.subheader("Macro & Commodities (5D)")
    macro_rows = []
    for k in [
        "vix",
        "usdinr",
        "crude",
        "us10y",
        "gold",
        "copper",
        "dxy",
        "sp500",
    ]:
      item = macro[k]
      lvl = (
          f"{item['prefix']}{item['level']:,.2f}"
          if not np.isnan(item["level"])
          else "N/A"
      )
      macro_rows.append({
          "Driver": item["label"],
          "Level": lvl,
          "5D Move": f"{item['pct_5d']:+.2f}%",
      })
    st.dataframe(pd.DataFrame(macro_rows), hide_index=True, width="stretch")

  with col_right:
    st.subheader(f"Live News & Event Feed ({ticker})")
    news_filter = st.radio(
        "Filter Headlines",
        ["All", "Bullish", "Bearish"],
        horizontal=True,
        label_visibility="collapsed",
    )
    filtered_news = []
    for h in headlines:
      if news_filter == "Bullish" and h["score"] < 0.15:
        continue
      if news_filter == "Bearish" and h["score"] > -0.15:
        continue
      filtered_news.append(h)

    if not filtered_news:
      st.info("No headlines match this filter right now.")
    else:
      for item in filtered_news[:6]:
        s = item["score"]
        tag = (
            "🟢 BULLISH"
            if s >= 0.15
            else ("🔴 BEARISH" if s <= -0.15 else "⚪ NEUTRAL")
        )
        title_html = (
            f'<a href="{item["link"]}" target="_blank" style="color:#f8fafc; text-decoration:none; font-weight:600;">{item["title"]}</a>'
            if item.get("link")
            else f'<span style="color:#f8fafc; font-weight:600;">{item["title"]}</span>'
        )
        st.markdown(
            f"""
            <div class="news-pill">
              <div style="font-size:0.78rem; color:#94a3b8; margin-bottom:3px;">
                <b>{tag}</b> &nbsp;•&nbsp; Score: <code>{s:+.2f}</code> &nbsp;•&nbsp; {item['source']}
              </div>
              <div style="font-size:0.88rem; line-height:1.35;">{title_html}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

  st.caption(
      f"Last synced & simulated at {time.strftime('%Y-%m-%d %H:%M:%S')}"
      f" (auto-refreshing every {refresh_sec}s)"
  )


def render_comparative_analysis_page():
  st.subheader("Comparative Analysis (2 or More Stocks)")
  st.caption(
      "Select 2 or more equities (or add extra NSE tickers below), click **Run Comparison**, and switch across **Real Time Analysis**, **Predictions**, and **Forecast**."
  )

  default_peers = [t for t in available_tickers if t != ticker][:2]
  chosen = st.multiselect(
      "Select Equities to Compare (2 or more)",
      available_tickers,
      default=[ticker] + default_peers[:2],
  )
  extra_comp = st.text_input(
      "Additional NSE Tickers (comma-separated, e.g. INFY.NS, TCS.NS)", ""
  ).strip().upper()

  final_list = list(dict.fromkeys(chosen))
  if extra_comp:
    for item_t in [x.strip() for x in extra_comp.split(",") if x.strip()]:
      if item_t not in final_list:
        final_list.append(item_t)

  if st.button("Run Comparison", type="primary"):
    if len(final_list) < 2:
      st.warning("Please select or enter at least 2 companies to compare.")
      return
    with st.spinner("Computing comparative Real Time, Predictions & Forecast..."):
      live_macro = fetch_live_macro_signals()
      st.session_state.comp_result = run_comparative_analysis(
          tickers=final_list,
          trained_tickers=trained_tickers,
          macro=live_macro,
          horizon_days=forecast_days,
          paths_count=min(n_paths, 1500),
      )

  res = st.session_state.comp_result
  if res is None:
    st.info(
        "Pick 2 or more companies above and click **Run Comparison** to populate the 3 tabs."
    )
    return

  st.caption(f"Snapshot generated at {res['generated_at']}")

  t1, t2, t3 = st.columns(3)
  if t1.button(
      "Real Time Analysis",
      width="stretch",
      type="primary"
      if st.session_state.comp_tab == "Real Time Analysis"
      else "secondary",
  ):
    st.session_state.comp_tab = "Real Time Analysis"
  if t2.button(
      "Predictions",
      width="stretch",
      type="primary"
      if st.session_state.comp_tab == "Predictions"
      else "secondary",
  ):
    st.session_state.comp_tab = "Predictions"
  if t3.button(
      "Forecast",
      width="stretch",
      type="primary"
      if st.session_state.comp_tab == "Forecast"
      else "secondary",
  ):
    st.session_state.comp_tab = "Forecast"

  tbl = res["table"]
  series_store = res["series"]
  active_tab = st.session_state.comp_tab
  palette = ["#38bdf8", "#a78bfa", "#34d399", "#f59e0b", "#f43f5e", "#22d3ee"]
  fill_palette = [
      "rgba(56, 189, 248, 0.14)",
      "rgba(167, 139, 250, 0.14)",
      "rgba(52, 211, 153, 0.14)",
      "rgba(245, 158, 11, 0.14)",
      "rgba(244, 63, 94, 0.14)",
      "rgba(34, 211, 238, 0.14)",
  ]

  scale_mode = st.radio(
      "Chart Y-Axis Scale",
      ["Actual Share Price (₹)", "Indexed % Growth (Start = 100)"],
      horizontal=True,
      key=f"scale_{active_tab}",
  )
  use_actual_inr = scale_mode == "Actual Share Price (₹)"

  if active_tab == "Real Time Analysis":
    c_fig = go.Figure()
    for idx, (sym, s_data) in enumerate(series_store.items()):
      y_vals = (
          s_data["actual_1y"] if use_actual_inr else s_data["indexed_1y"]
      )
      spot_y = (
          s_data["spot"]
          if use_actual_inr
          else float(s_data["indexed_1y"].iloc[-1])
      )
      lbl_suffix = (
          f"₹{s_data['spot']:,.2f}" if use_actual_inr else f"{spot_y:.1f}"
      )
      c_fig.add_trace(
          go.Scatter(
              x=y_vals.index,
              y=y_vals.values,
              mode="lines",
              line=dict(color=palette[idx % len(palette)], width=2.4),
              name=f"{sym} ({lbl_suffix})",
          )
      )
      c_fig.add_trace(
          go.Scatter(
              x=[y_vals.index[-1]],
              y=[spot_y],
              mode="markers",
              marker=dict(color=palette[idx % len(palette)], size=9),
              showlegend=False,
          )
      )

    c_fig.update_layout(
        height=370,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(17, 24, 39, 0.45)",
        font=dict(color="#e5e7eb", size=12),
        margin=dict(l=15, r=15, t=35, b=15),
        xaxis=dict(
            title="1-Year Historical Price Trajectory",
            showgrid=True,
            gridcolor="rgba(148, 163, 184, 0.12)",
        ),
        yaxis=dict(
            title=(
                "Actual Share Price (₹)"
                if use_actual_inr
                else "Indexed Performance (Start = 100)"
            ),
            showgrid=True,
            gridcolor="rgba(148, 163, 184, 0.12)",
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            bgcolor="rgba(0,0,0,0)",
        ),
        hovermode="x unified",
    )
    st.plotly_chart(c_fig, width="stretch")

    rt_cols = [
        "Ticker",
        "Benchmark",
        "Start 1Y (₹)",
        "Spot (₹)",
        "1Y Return (%)",
        "1Y Ann. Vol (%)",
        "14D RSI",
        "News Sent",
    ]
    st.dataframe(tbl[rt_cols], hide_index=True, width="stretch")

    best_1y = tbl.sort_values("1Y Return (%)", ascending=False).iloc[0]
    lowest_vol = tbl.sort_values("1Y Ann. Vol (%)", ascending=True).iloc[0]
    st.markdown(
        f"""
        <div class="insight-card pos">
          <div style="font-size:1.0rem; font-weight:700; margin-bottom:6px;">Real-Time Relative Snapshot</div>
          <div style="font-size:0.9rem; color:#cbd5e1; line-height:1.5;">
            <b>1Y Leader:</b> {best_1y['Ticker']} ({best_1y['1Y Return (%)']:+.2f}%, Spot ₹{best_1y['Spot (₹)']:,.2f}) &nbsp;•&nbsp;
            <b>Calmest Volatility:</b> {lowest_vol['Ticker']} ({lowest_vol['1Y Ann. Vol (%)']:.2f}% ann. vol).
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

  elif active_tab == "Predictions":
    p_fig = go.Figure()
    for idx, (sym, s_data) in enumerate(series_store.items()):
      aud = s_data["audit"]
      col = palette[idx % len(palette)]
      act_s = s_data["actual_1y"]
      if aud is not None:
        base_s0 = max(float(aud["past_spot"]), 1e-6)
        act_y = act_s if use_actual_inr else (act_s / base_s0) * 100.0
        pred_y = (
            aud["p50"]
            if use_actual_inr
            else (np.array(aud["p50"]) / base_s0) * 100.0
        )
        p_fig.add_trace(
            go.Scatter(
                x=act_y.index,
                y=act_y.values,
                mode="lines",
                line=dict(color=col, width=2.4),
                name=f"{sym} Actual",
            )
        )
        p_fig.add_trace(
            go.Scatter(
                x=aud["dates"],
                y=pred_y,
                mode="lines",
                line=dict(color=col, width=2.0, dash="dot"),
                name=f"{sym} Dec 2025 Target",
            )
        )

    p_fig.update_layout(
        height=370,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(17, 24, 39, 0.45)",
        font=dict(color="#e5e7eb", size=12),
        margin=dict(l=15, r=15, t=35, b=15),
        xaxis=dict(
            title="Dec 2025 Prediction Path (Dotted) vs. Actual Movement (Solid)",
            showgrid=True,
            gridcolor="rgba(148, 163, 184, 0.12)",
        ),
        yaxis=dict(
            title=(
                "Share Price (₹)"
                if use_actual_inr
                else "Indexed vs. Dec 2025 Start (=100)"
            ),
            showgrid=True,
            gridcolor="rgba(148, 163, 184, 0.12)",
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            bgcolor="rgba(0,0,0,0)",
        ),
        hovermode="x unified",
    )
    st.plotly_chart(p_fig, width="stretch")

    pred_cols = [
        "Ticker",
        "Dec 2025 Spot (₹)",
        "Spot (₹)",
        "Dec 2025 Target (₹)",
        "Past Dev (%)",
        "In 80% Cone",
        "Realized Sec (%)",
        "Sector Beta",
    ]
    st.dataframe(tbl[pred_cols], hide_index=True, width="stretch")

    notes = []
    for _, r in tbl.iterrows():
      dev_v = r["Past Dev (%)"]
      if pd.isna(dev_v):
        notes.append(f"<b>{r['Ticker']}</b>: Insufficient pre-cutoff history.")
        continue
      if dev_v > 8.0:
        outcome = f"<b>outperformed</b> past target by {dev_v:+.1f}%"
      elif dev_v < -8.0:
        outcome = f"<b>underperformed</b> past target by {dev_v:+.1f}%"
      else:
        outcome = f"tracked closely ({dev_v:+.1f}%)"
      notes.append(
          f"<b>{r['Ticker']}</b> {outcome} ({r['In 80% Cone']} cone) amid {r['Realized Sec (%)']:+.1f}% benchmark move and {r['Sector Beta']:.2f} beta."
      )

    st.markdown(
        f"""
        <div class="insight-card warn">
          <div style="font-size:1.0rem; font-weight:700; margin-bottom:6px;">Past Prediction vs. Present Breakdown</div>
          <div style="font-size:0.9rem; color:#cbd5e1; line-height:1.55;">
            {"<br>".join(notes)}
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

  else:
    f_fig = go.Figure()
    for idx, (sym, s_data) in enumerate(series_store.items()):
      col = palette[idx % len(palette)]
      f_col = fill_palette[idx % len(fill_palette)]
      spot_v = max(float(s_data["spot"]), 1e-6)
      rec_s = s_data["actual_1y"].tail(45)

      rec_y = (
          rec_s.values if use_actual_inr else (rec_s.values / spot_v) * 100.0
      )
      med_y = (
          s_data["fwd_p50"]
          if use_actual_inr
          else (np.array(s_data["fwd_p50"]) / spot_v) * 100.0
      )
      lo_y = (
          s_data["fwd_p10"]
          if use_actual_inr
          else (np.array(s_data["fwd_p10"]) / spot_v) * 100.0
      )
      hi_y = (
          s_data["fwd_p90"]
          if use_actual_inr
          else (np.array(s_data["fwd_p90"]) / spot_v) * 100.0
      )
      f_dates = s_data["fwd_dates"]

      f_fig.add_trace(
          go.Scatter(
              x=np.concatenate([f_dates, f_dates[::-1]]),
              y=np.concatenate([hi_y, lo_y[::-1]]),
              fill="toself",
              fillcolor=f_col,
              line=dict(color="rgba(0,0,0,0)"),
              hoverinfo="skip",
              name=f"{sym} 80% Cone",
          )
      )
      f_fig.add_trace(
          go.Scatter(
              x=rec_s.index,
              y=rec_y,
              mode="lines",
              line=dict(color=col, width=2.0),
              showlegend=False,
          )
      )
      f_fig.add_trace(
          go.Scatter(
              x=f_dates,
              y=med_y,
              mode="lines",
              line=dict(color=col, width=2.5, dash="dash"),
              name=f"{sym} {forecast_days}d Forecast",
          )
      )

    f_fig.update_layout(
        height=370,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(17, 24, 39, 0.45)",
        font=dict(color="#e5e7eb", size=12),
        margin=dict(l=15, r=15, t=35, b=15),
        xaxis=dict(
            title=f"Recent Price -> {forecast_days}-Day Forward Forecast Comparison",
            showgrid=True,
            gridcolor="rgba(148, 163, 184, 0.12)",
        ),
        yaxis=dict(
            title=(
                "Projected Share Price (₹)"
                if use_actual_inr
                else "Projected Indexed Growth (Spot = 100)"
            ),
            showgrid=True,
            gridcolor="rgba(148, 163, 184, 0.12)",
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            bgcolor="rgba(0,0,0,0)",
        ),
        hovermode="x unified",
    )
    st.plotly_chart(f_fig, width="stretch")

    f_cols = [
        "Ticker",
        "Spot (₹)",
        f"{forecast_days}d Median (₹)",
        f"{forecast_days}d Upside (%)",
        "80% Low (₹)",
        "80% High (₹)",
        "Stress Prob (%)",
        "Drift Adj (%)",
    ]
    st.dataframe(tbl[f_cols], hide_index=True, width="stretch")

    f_notes = []
    for _, r in tbl.iterrows():
      up_v = r[f"{forecast_days}d Upside (%)"]
      tone = (
          "positive"
          if up_v >= 3.0
          else ("negative" if up_v <= -3.0 else "neutral")
      )
      f_notes.append(
          f"<b>{r['Ticker']}</b> is <b>{tone}</b> ({up_v:+.1f}% to ₹{r[f'{forecast_days}d Median (₹)']:,.2f}) with <b>{r['Stress Prob (%)']:.1f}%</b> stress probability and <b>{r['Drift Adj (%)']:+.2f}%</b> net signal drift adjustment."
      )

    top_f = tbl.sort_values(f"{forecast_days}d Upside (%)", ascending=False).iloc[
        0
    ]
    card_cls = "pos" if top_f[f"{forecast_days}d Upside (%)"] >= 0 else "neg"
    st.markdown(
        f"""
        <div class="insight-card {card_cls}">
          <div style="font-size:1.0rem; font-weight:700; margin-bottom:6px;">Forward Forecast Drivers ({forecast_days} Trading Days)</div>
          <div style="font-size:0.9rem; color:#cbd5e1; line-height:1.55;">
            {"<br>".join(f_notes)}
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


if st.session_state.active_page == "Home":
  render_home_page()
elif st.session_state.active_page == "Stock Deep-Dive (Everything)":
  render_stock_deep_dive_page()
elif st.session_state.active_page == "OG Regime Studio":
  render_og_regime_studio_page()
else:
  render_comparative_analysis_page()
