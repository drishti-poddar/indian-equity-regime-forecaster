import base64
import json
from pathlib import Path
import time
from html import escape
from urllib.parse import urlparse
import feedparser
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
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
    page_title="EQUITAS | Equity Intelligence Platform",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

      [data-testid="stSidebar"], [data-testid="collapsedControl"] {
        display: none !important;
      }
      html {
        scroll-behavior: smooth;
      }
      .stApp {
        background: radial-gradient(circle at 75% 15%, rgba(30, 58, 138, 0.22) 0%, #050811 55%);
        color: #f8fafc;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
      }
      h1, h2, h3, h4, .brand-title, .hero-main-title, .suite-heading, .mod-title, .page-header-title {
        font-family: 'Space Grotesk', sans-serif !important;
      }
      .block-container {
        padding-top: 0.75rem;
        padding-bottom: 2.5rem;
        max-width: 1440px;
      }
      .top-bar {
        background: linear-gradient(90deg, rgba(8, 13, 26, 0.96) 0%, rgba(15, 23, 42, 0.94) 100%);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 14px;
        padding: 10px 18px;
        margin-bottom: 18px;
        box-shadow: 0 8px 28px rgba(2, 6, 23, 0.45);
      }
      [data-testid="stButton"] button[kind="primary"] {
        background: linear-gradient(110deg, #6545d8, #7845df) !important;
        border-color: #a78bfa !important;
        color: white !important;
      }
      [data-testid="stButton"] button[kind="secondary"] {
        background: #101827 !important;
        border-color: #334155 !important;
        color: #e2e8f0 !important;
      }
      [data-testid="stButton"] button:hover { border-color: #2dd4bf !important; }
      .brand-title {
        font-size: 1.38rem;
        font-weight: 700;
        letter-spacing: 0.06em;
        background: linear-gradient(90deg, #a78bfa 0%, #2dd4bf 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        line-height: 1.1;
      }
      .brand-sub {
        display: block;
        font-family: 'Inter', sans-serif;
        font-size: 0.68rem;
        font-weight: 600;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        color: #94a3b8;
        -webkit-text-fill-color: #94a3b8;
        margin-top: 2px;
      }
      .hero-stage {
        background: linear-gradient(135deg, rgba(13, 20, 38, 0.92) 0%, rgba(8, 12, 24, 0.96) 100%);
        border: 1px solid rgba(167, 139, 250, 0.24);
        border-radius: 18px;
        padding: 28px 32px;
        margin-bottom: 24px;
        box-shadow: 0 14px 40px rgba(2, 6, 23, 0.55);
      }
      .hero-descriptor {
        font-size: 0.76rem;
        font-weight: 700;
        letter-spacing: 0.18em;
        color: #2dd4bf;
        margin-bottom: 6px;
      }
      .hero-main-title {
        font-size: 3.1rem;
        font-weight: 700;
        letter-spacing: 0.04em;
        margin: 0 0 6px 0;
        line-height: 1.05;
      }
      .hero-accent-purple { color: #a78bfa; }
      .hero-accent-teal { color: #2dd4bf; }
      .hero-tagline {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.2rem;
        font-weight: 600;
        color: #e2e8f0;
        margin-bottom: 12px;
      }
      .hero-desc {
        color: #94a3b8;
        font-size: 0.95rem;
        line-height: 1.6;
        max-width: 740px;
        margin-bottom: 16px;
      }
      .hero-pills {
        display: flex;
        gap: 14px;
        flex-wrap: wrap;
        font-size: 0.82rem;
        font-weight: 600;
        color: #cbd5e1;
      }
      .index-card {
        background: rgba(15, 23, 42, 0.82);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 12px;
        padding: 14px 18px;
        margin-bottom: 12px;
        display: flex;
        justify-content: space-between;
        align-items: center;
      }
      .index-name {
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        color: #94a3b8;
      }
      .index-val {
        font-size: 1.28rem;
        font-weight: 700;
        color: #f8fafc;
        margin-top: 2px;
      }
      .index-pos { color: #10b981; font-weight: 700; font-size: 0.92rem; }
      .index-neg { color: #f43f5e; font-weight: 700; font-size: 0.92rem; }
      .suite-heading {
        font-size: 1.15rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        color: #f8fafc;
        margin-top: 8px;
      }
      .suite-sub {
        font-size: 0.88rem;
        color: #94a3b8;
        margin-bottom: 16px;
      }
      .mod-card {
        background: rgba(13, 20, 38, 0.88);
        border-radius: 14px;
        padding: 20px;
        min-height: 290px;
        margin-bottom: 10px;
        border: 1px solid rgba(148, 163, 184, 0.16);
      }
      .mod-card.teal { border-top: 3px solid #2dd4bf; }
      .mod-card.purple { border-top: 3px solid #a78bfa; }
      .mod-card.amber { border-top: 3px solid #f59e0b; }
      .mod-title { font-size: 1.02rem; font-weight: 700; color: #f8fafc; }
      .mod-sub-teal { font-size: 0.78rem; font-weight: 600; color: #2dd4bf; }
      .mod-sub-purple { font-size: 0.78rem; font-weight: 600; color: #a78bfa; }
      .mod-sub-amber { font-size: 0.78rem; font-weight: 600; color: #fbbf24; }
      .mod-copy {
        font-size: 0.86rem;
        color: #cbd5e1;
        line-height: 1.5;
        margin: 14px 0;
      }
      .feat-grid {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 7px 10px;
        font-size: 0.78rem;
        color: #94a3b8;
      }
      .creator-box {
        background: rgba(13, 20, 38, 0.85);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 14px;
        padding: 20px 24px;
        margin-top: 24px;
      }
      .creator-avatar {
        width: 58px;
        height: 58px;
        border-radius: 50%;
        background: linear-gradient(135deg, #a78bfa 0%, #2dd4bf 100%);
        color: #050811;
        font-family: 'Space Grotesk', sans-serif;
        font-weight: 700;
        font-size: 1.25rem;
        display: flex;
        align-items: center;
        justify-content: center;
      }
      .page-header {
        background: linear-gradient(90deg, rgba(15, 23, 42, 0.92) 0%, rgba(11, 17, 32, 0.96) 100%);
        border: 1px solid rgba(167, 139, 250, 0.22);
        border-radius: 14px;
        padding: 18px 24px;
        margin-bottom: 18px;
      }
      .page-header-title {
        font-size: 1.45rem;
        font-weight: 700;
        color: #f8fafc;
      }
      .page-header-sub {
        font-size: 0.86rem;
        color: #94a3b8;
        margin-top: 4px;
      }
      .crw-header {
        background: linear-gradient(135deg, rgba(13, 20, 38, 0.96) 0%, rgba(9, 14, 28, 0.98) 100%);
        border: 1px solid rgba(167, 139, 250, 0.28);
        border-left: 4px solid #2dd4bf;
        border-radius: 14px;
        padding: 20px 24px;
        margin-top: 8px;
        margin-bottom: 14px;
        box-shadow: 0 10px 30px rgba(2, 6, 23, 0.5);
      }
      .crw-top-grid {
        display: flex;
        justify-content: space-between;
        align-items: flex-start;
        gap: 24px;
        flex-wrap: wrap;
      }
      .crw-identity {
        display: flex;
        gap: 16px;
        align-items: flex-start;
        max-width: 780px;
      }
      .crw-logo-box {
        width: 56px;
        height: 56px;
        border-radius: 12px;
        background: rgba(15, 23, 42, 0.95);
        border: 1px solid rgba(148, 163, 184, 0.22);
        display: flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
        overflow: hidden;
      }
      .crw-logo-fallback {
        width: 100%;
        height: 100%;
        display: flex;
        align-items: center;
        justify-content: center;
        font-family: 'Space Grotesk', sans-serif;
        font-weight: 700;
        font-size: 1.15rem;
        color: #2dd4bf;
        background: rgba(45, 212, 191, 0.10);
      }
      .crw-co-name {
        font-family: 'Space Grotesk', sans-serif !important;
        font-size: 1.55rem !important;
        font-weight: 700 !important;
        color: #f8fafc !important;
        margin: 0 0 6px 0 !important;
        padding: 0 !important;
        line-height: 1.15 !important;
      }
      .crw-badges {
        display: flex;
        gap: 8px;
        flex-wrap: wrap;
        margin-bottom: 8px;
      }
      .crw-badge-ticker {
        background: rgba(167, 139, 250, 0.16);
        border: 1px solid rgba(167, 139, 250, 0.42);
        color: #ddd6fe;
        font-size: 0.75rem;
        font-weight: 700;
        padding: 2px 9px;
        border-radius: 6px;
      }
      .crw-badge-bse {
        background: rgba(56, 189, 248, 0.12);
        border: 1px solid rgba(56, 189, 248, 0.32);
        color: #bae6fd;
        font-size: 0.75rem;
        font-weight: 600;
        padding: 2px 9px;
        border-radius: 6px;
      }
      .crw-badge-sector {
        background: rgba(45, 212, 191, 0.12);
        border: 1px solid rgba(45, 212, 191, 0.34);
        color: #99f6e4;
        font-size: 0.75rem;
        font-weight: 600;
        padding: 2px 9px;
        border-radius: 6px;
      }
      .crw-short-desc {
        font-size: 0.84rem;
        color: #94a3b8;
        line-height: 1.48;
      }
      .crw-quote-block {
        text-align: right;
        min-width: 260px;
      }
      .crw-price-main {
        font-family: 'Inter', sans-serif;
        font-size: 2.05rem;
        font-weight: 700;
        color: #f8fafc;
        line-height: 1.1;
      }
      .crw-delta-pos {
        color: #10b981;
        font-weight: 700;
        font-size: 0.9rem;
        margin-top: 4px;
      }
      .crw-delta-neg {
        color: #f43f5e;
        font-weight: 700;
        font-size: 0.9rem;
        margin-top: 4px;
      }
      .crw-sub-pills {
        display: flex;
        justify-content: flex-end;
        gap: 12px;
        font-size: 0.78rem;
        color: #94a3b8;
        margin-top: 8px;
      }
      .crw-range-wrap {
        margin-top: 10px;
      }
      .crw-range-labels {
        display: flex;
        justify-content: space-between;
        font-size: 0.72rem;
        color: #94a3b8;
        margin-bottom: 4px;
      }
      .crw-range-track {
        position: relative;
        height: 6px;
        background: rgba(148, 163, 184, 0.22);
        border-radius: 999px;
      }
      .crw-range-dot {
        position: absolute;
        top: -3px;
        width: 12px;
        height: 12px;
        border-radius: 50%;
        background: #2dd4bf;
        border: 2px solid #050811;
        transform: translateX(-50%);
      }
      .crw-snapshot-grid {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 10px;
        margin-bottom: 14px;
      }
      @media (max-width: 1100px) {
        .crw-snapshot-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
      }
      .crw-snap-cell {
        background: rgba(13, 20, 38, 0.9);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 10px;
        padding: 10px 12px;
        cursor: help;
        transition: border-color 0.18s ease;
      }
      .crw-snap-cell:hover {
        border-color: rgba(45, 212, 191, 0.55);
      }
      .crw-snap-lbl {
        display: flex;
        justify-content: space-between;
        align-items: center;
        font-size: 0.72rem;
        font-weight: 600;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.04em;
      }
      .crw-info-icon {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 14px;
        height: 14px;
        border-radius: 50%;
        background: rgba(148, 163, 184, 0.18);
        color: #cbd5e1;
        font-size: 0.64rem;
        text-transform: lowercase;
      }
      .crw-snap-val {
        font-size: 1.02rem;
        font-weight: 700;
        color: #f8fafc;
        margin-top: 4px;
      }
      .crw-sticky-nav {
        position: sticky;
        top: 0;
        z-index: 99;
        background: rgba(8, 13, 26, 0.95);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 10px;
        padding: 9px 16px;
        margin-bottom: 18px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 10px;
      }
      .crw-nav-links {
        display: flex;
        gap: 16px;
        flex-wrap: wrap;
      }
      .crw-nav-link {
        color: #cbd5e1 !important;
        text-decoration: none !important;
        font-size: 0.82rem;
        font-weight: 600;
        padding: 3px 8px;
        border-radius: 6px;
        transition: all 0.15s ease;
      }
      .crw-nav-link:hover {
        color: #2dd4bf !important;
        background: rgba(45, 212, 191, 0.12);
      }
      .crw-sec-heading {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.22rem;
        font-weight: 700;
        color: #f8fafc;
        margin-top: 22px;
        padding-top: 12px;
        border-top: 1px solid rgba(148, 163, 184, 0.14);
      }
      .crw-sec-sub {
        font-size: 0.83rem;
        color: #94a3b8;
        margin-bottom: 12px;
      }
      .crw-perf-box {
        background: rgba(13, 20, 38, 0.9);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 12px;
        padding: 14px 16px;
      }
      .crw-perf-row {
        display: flex;
        justify-content: space-between;
        font-size: 0.83rem;
        padding: 6px 0;
        border-bottom: 1px solid rgba(148, 163, 184, 0.08);
      }
      .crw-event-card {
        background: rgba(13, 20, 38, 0.88);
        border: 1px solid rgba(148, 163, 184, 0.15);
        border-radius: 10px;
        padding: 11px 14px;
        margin-bottom: 9px;
      }
      .crw-news-anchor {
        color: #e2e8f0 !important;
        text-decoration: none !important;
        font-size: 0.88rem;
        font-weight: 600;
        line-height: 1.4;
      }
      .crw-news-anchor:hover {
        color: #2dd4bf !important;
        text-decoration: underline !important;
      }
      .insight-card {
        background: rgba(15, 23, 42, 0.85);
        border-radius: 10px;
        padding: 12px 16px;
        margin: 10px 0 14px 0;
        font-size: 0.88rem;
        color: #e2e8f0;
      }
      .insight-card.pos { border-left: 4px solid #10b981; }
      .insight-card.warn { border-left: 4px solid #f59e0b; }
      .news-pill {
        background: rgba(15, 23, 42, 0.8);
        border: 1px solid rgba(148, 163, 184, 0.14);
        border-radius: 8px;
        padding: 8px 12px;
        margin-bottom: 6px;
        font-size: 0.84rem;
      }
      .footer-bar {
        text-align: center;
        font-size: 0.78rem;
        color: #64748b;
        margin-top: 32px;
        padding-top: 14px;
        border-top: 1px solid rgba(148, 163, 184, 0.14);
      }
    </style>
    """,
    unsafe_allow_html=True,
)

PAGES = [
    "Market Overview",
    "Equity Research",
    "Regime Intelligence",
    "Comparative Analytics",
]

DEFAULT_SECTOR_MAP = {
    "RELIANCE.NS": "^NSEI",
    "TCS.NS": "^CNXIT",
    "INFY.NS": "^CNXIT",
    "WIPRO.NS": "^CNXIT",
    "HCLTECH.NS": "^CNXIT",
    "TECHM.NS": "^CNXIT",
    "HDFCBANK.NS": "^NSEBANK",
    "ICICIBANK.NS": "^NSEBANK",
    "SBIN.NS": "^NSEBANK",
    "KOTAKBANK.NS": "^NSEBANK",
    "AXISBANK.NS": "^NSEBANK",
    "BAJFINANCE.NS": "^NSEI",
    "BHARTIARTL.NS": "^NSEI",
    "ITC.NS": "^CNXFMCG",
    "HINDUNILVR.NS": "^CNXFMCG",
    "NESTLEIND.NS": "^CNXFMCG",
    "LT.NS": "^NSEI",
    "MARUTI.NS": "^CNXAUTO",
    "TATAMOTORS.NS": "^CNXAUTO",
    "M&M.NS": "^CNXAUTO",
    "SUNPHARMA.NS": "^CNXPHARMA",
    "DRREDDY.NS": "^CNXPHARMA",
    "CIPLA.NS": "^CNXPHARMA",
    "APOLLOHOSP.NS": "^CNXPHARMA",
    "TATASTEEL.NS": "^CNXMETAL",
    "HINDALCO.NS": "^CNXMETAL",
    "JSWSTEEL.NS": "^CNXMETAL",
    "NTPC.NS": "^NSEI",
    "POWERGRID.NS": "^NSEI",
    "ONGC.NS": "^NSEI",
    "ASIANPAINT.NS": "^NSEI",
    "TITAN.NS": "^NSEI",
    "ULTRACEMCO.NS": "^NSEI",
    "ADANIENT.NS": "^NSEI",
    "ADANIPORTS.NS": "^NSEI",
}

COMPANY_DIRECTORY = {
    "RELIANCE.NS": "Reliance Industries Ltd.",
    "TCS.NS": "Tata Consultancy Services Ltd.",
    "INFY.NS": "Infosys Ltd.",
    "WIPRO.NS": "Wipro Ltd.",
    "HCLTECH.NS": "HCL Technologies Ltd.",
    "TECHM.NS": "Tech Mahindra Ltd.",
    "HDFCBANK.NS": "HDFC Bank Ltd.",
    "ICICIBANK.NS": "ICICI Bank Ltd.",
    "SBIN.NS": "State Bank of India",
    "KOTAKBANK.NS": "Kotak Mahindra Bank Ltd.",
    "AXISBANK.NS": "Axis Bank Ltd.",
    "BAJFINANCE.NS": "Bajaj Finance Ltd.",
    "BHARTIARTL.NS": "Bharti Airtel Ltd.",
    "ITC.NS": "ITC Ltd.",
    "HINDUNILVR.NS": "Hindustan Unilever Ltd.",
    "NESTLEIND.NS": "Nestle India Ltd.",
    "LT.NS": "Larsen & Toubro Ltd.",
    "MARUTI.NS": "Maruti Suzuki India Ltd.",
    "TATAMOTORS.NS": "Tata Motors Ltd.",
    "M&M.NS": "Mahindra & Mahindra Ltd.",
    "SUNPHARMA.NS": "Sun Pharmaceutical Industries Ltd.",
    "DRREDDY.NS": "Dr. Reddy's Laboratories Ltd.",
    "CIPLA.NS": "Cipla Ltd.",
    "APOLLOHOSP.NS": "Apollo Hospitals Enterprise Ltd.",
    "TATASTEEL.NS": "Tata Steel Ltd.",
    "HINDALCO.NS": "Hindalco Industries Ltd.",
    "JSWSTEEL.NS": "JSW Steel Ltd.",
    "NTPC.NS": "NTPC Ltd.",
    "POWERGRID.NS": "Power Grid Corporation of India Ltd.",
    "ONGC.NS": "Oil & Natural Gas Corporation Ltd.",
    "ASIANPAINT.NS": "Asian Paints Ltd.",
    "TITAN.NS": "Titan Company Ltd.",
    "ULTRACEMCO.NS": "UltraTech Cement Ltd.",
    "ADANIENT.NS": "Adani Enterprises Ltd.",
    "ADANIPORTS.NS": "Adani Ports and Special Economic Zone Ltd.",
}


@st.cache_resource
def get_sentiment_analyzer() -> SentimentIntensityAnalyzer:
  return SentimentIntensityAnalyzer()


@st.cache_data
def load_trained_params() -> dict:
  root = Path(__file__).resolve().parent
  for name in ("calibrated_params.json", "calibrated_params (1).json", "trained_params.json"):
    p = root / name
    if p.exists():
      try:
        bundle = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(bundle.get("tickers"), dict) and bundle["tickers"]:
          return bundle
      except (OSError, ValueError, AttributeError):
        continue
  st.warning("Calibration file missing or invalid. Using dynamic calibration.")
  return {"tickers": {}}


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
    stress_prob_init: float,
    p_stay_normal: float = 0.95,
    p_stay_stress: float = 0.85,
    n_steps: int = 252,
    n_paths: int = 2000,
    seed: int = 42,
) -> np.ndarray:
  rng = np.random.default_rng(seed)
  dt = 1.0 / 252.0
  paths = np.zeros((n_paths, n_steps + 1), dtype=float)
  paths[:, 0] = s0

  regime = rng.random(n_paths) < stress_prob_init
  sec_shocks = rng.normal(
      (sec_mu - 0.5 * sec_vol**2) * dt,
      sec_vol * np.sqrt(dt),
      size=(n_paths, n_steps),
  )
  idio_z = rng.normal(0.0, 1.0, size=(n_paths, n_steps))
  trans_u = rng.random((n_paths, n_steps))

  for t in range(n_steps):
    stay_prob = np.where(regime, p_stay_stress, p_stay_normal)
    flip = trans_u[:, t] > stay_prob
    regime = np.where(flip, ~regime, regime)

    mu_t = np.where(regime, stress_mu, normal_mu)
    vol_t = np.where(regime, stress_vol, normal_vol)
    idio_ret = (mu_t - 0.5 * vol_t**2) * dt + vol_t * np.sqrt(dt) * idio_z[:, t]
    tot_ret = 0.35 * sector_beta * sec_shocks[:, t] + 0.65 * idio_ret
    paths[:, t + 1] = paths[:, t] * np.exp(tot_ret)

  return paths


@st.cache_data(ttl=180)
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
def fetch_benchmark_snapshot() -> dict:
  snap = {
      "nifty": {"val": 24736.40, "chg": 1.26},
      "sensex": {"val": 81337.41, "chg": 1.32},
  }
  for key, sym in [("nifty", "^NSEI"), ("sensex", "^BSESN")]:
    try:
      hist = yf.Ticker(sym).history(period="5d", timeout=6)["Close"].dropna()
      if len(hist) >= 2:
        latest = float(hist.iloc[-1])
        prev = float(hist.iloc[-2])
        pct = ((latest / max(prev, 1e-6)) - 1.0) * 100.0
        snap[key] = {"val": latest, "chg": pct}
    except Exception:
      pass
  return snap


@st.cache_data(ttl=300)
def fetch_ohlcv_history(ticker: str, period: str = "max") -> pd.DataFrame:
  try:
    df = yf.Ticker(ticker).history(period=period, timeout=10)
    if df is not None and not df.empty:
      keep = [
          c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns
      ]
      out = df[keep].dropna().copy()
      idx = pd.to_datetime(out.index)
      if idx.tz is not None:
        idx = idx.tz_localize(None)
      out.index = idx
      return out.sort_index()
  except Exception:
    pass
  return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])


@st.cache_data(ttl=600)
def fetch_stock_deep_fundamentals(ticker: str) -> dict:
  info = {}
  div_series = pd.Series(dtype=float)
  inc_df = pd.DataFrame()
  q_inc_df = pd.DataFrame()
  bs_df = pd.DataFrame()
  q_bs_df = pd.DataFrame()
  cf_df = pd.DataFrame()
  q_cf_df = pd.DataFrame()
  cal_df = pd.DataFrame()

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
      pass
    try:
      q_inc = t_obj.quarterly_income_stmt
      if q_inc is not None and not q_inc.empty:
        q_inc_df = q_inc.copy()
    except Exception:
      pass
    try:
      bs = t_obj.balance_sheet
      if bs is not None and not bs.empty:
        bs_df = bs.copy()
    except Exception:
      pass
    try:
      q_bs = t_obj.quarterly_balance_sheet
      if q_bs is not None and not q_bs.empty:
        q_bs_df = q_bs.copy()
    except Exception:
      pass
    try:
      cf = t_obj.cashflow
      if cf is not None and not cf.empty:
        cf_df = cf.copy()
    except Exception:
      pass
    try:
      q_cf = t_obj.quarterly_cashflow
      if q_cf is not None and not q_cf.empty:
        q_cf_df = q_cf.copy()
    except Exception:
      pass
    try:
      cal_raw = t_obj.calendar
      if isinstance(cal_raw, pd.DataFrame) and not cal_raw.empty:
        cal_df = cal_raw.copy()
      elif isinstance(cal_raw, dict) and cal_raw:
        cal_df = pd.DataFrame({
            "Event": list(cal_raw.keys()),
            "Details": [str(v) for v in cal_raw.values()],
        })
    except Exception:
      pass
  except Exception:
    pass

  return {
      "info": info,
      "dividends": div_series,
      "income_stmt": inc_df,
      "quarterly_income_stmt": q_inc_df,
      "balance_sheet": bs_df,
      "quarterly_balance_sheet": q_bs_df,
      "cashflow": cf_df,
      "quarterly_cashflow": q_cf_df,
      "calendar": cal_df,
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


def _get_latest_val(stmt: pd.DataFrame, row_candidates: list[str]) -> float | None:
  s = _extract_statement_rows(stmt, row_candidates)
  if s is not None and not s.empty:
    val = float(s.iloc[-1])
    if not np.isnan(val):
      return val
  return None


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
  clean_name = ticker.replace(".NS", "").replace(".BO", "")
  headlines = []

  try:
    for item in (yf.Ticker(ticker).news or [])[:12]:
      content = (
          item.get("content", {})
          if isinstance(item.get("content"), dict)
          else {}
      )
      title = item.get("title") or content.get("title", "")
      link = item.get("link") or content.get("canonicalUrl", {}).get("url", "")
      pub_dt = content.get("pubDate") or item.get("providerPublishTime", "")
      if isinstance(pub_dt, (int, float)) and pub_dt > 0:
        pub_str = pd.to_datetime(pub_dt, unit="s").strftime("%Y-%m-%d")
      elif isinstance(pub_dt, str) and pub_dt:
        pub_str = pub_dt[:10]
      else:
        pub_str = "Recent"
      if title:
        headlines.append((title.strip(), link, "Yahoo Finance", pub_str))
  except Exception:
    pass

  try:
    rss_url = f"https://news.google.com/rss/search?q={clean_name}+NSE+stock&hl=en-IN&gl=IN&ceid=IN:en"
    feed = feedparser.parse(rss_url)
    for entry in feed.entries[:12]:
      pub_raw = getattr(entry, "published", "")
      pub_str = pub_raw[:16] if pub_raw else "Recent"
      headlines.append(
          (entry.title.strip(), getattr(entry, "link", ""), "Google News", pub_str)
      )
  except Exception:
    pass

  seen = set()
  scored = []
  for title, link, source, pub_str in headlines:
    key = title.lower()
    if key not in seen:
      seen.add(key)
      score = float(sa.polarity_scores(title)["compound"])
      scored.append({
          "title": title,
          "score": score,
          "source": source,
          "link": link,
          "published": pub_str,
      })

  avg_sent = float(np.mean([x["score"] for x in scored])) if scored else 0.0
  return avg_sent, scored[:12]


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
    set(DEFAULT_SECTOR_MAP.keys())
    | set(trained_tickers.keys())
    | set(COMPANY_DIRECTORY.keys())
)

defaults = {
    "active_page": "Market Overview",
    "active_ticker": "DRREDDY.NS"
    if "DRREDDY.NS" in available_tickers
    else available_tickers[0],
    "prev_spot": None,
    "prev_median": None,
    "top_graph_mode": "Last Year vs. Present",
    "comp_tab": "Real Time Analysis",
    "comp_result": None,
    "w_news": 1.0,
    "w_macro": 1.0,
    "w_tech": 1.0,
    "w_shift": 0.0,
    "forecast_days": 252,
    "n_paths": 2000,
    "refresh_sec": 15,
}
for k, v in defaults.items():
  if k not in st.session_state:
    st.session_state[k] = v


EQ_STYLE = '<style>\n@import url(\'https://fonts.googleapis.com/css2?family=Libre+Baskerville:wght@400;700&family=Inter:wght@400;500;600;700&display=swap\');\n[data-testid="stMainBlockContainer"], .block-container {padding-top:4.1rem!important;padding-bottom:1rem!important;max-width:1700px!important;padding-left:2rem!important;padding-right:2rem!important;}\n[data-testid="stHeader"] {background:#090e19!important;}\n.st-key-equitas_nav {position:sticky;top:3.5rem;z-index:99;background:#0b111d;border-bottom:1px solid #34415c;padding:7px 0;}\n.st-key-equitas_nav button {min-height:38px!important;font-size:13px!important;white-space:normal;}\n.eqhero {position:relative;overflow:hidden;min-height:230px;padding:20px 30px;border-bottom:1px solid #34415c;background:linear-gradient(90deg,#0a111d 38%,#0a111dcc 65%,#0a111d00),url(data:image/webp;base64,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) right center/auto 100% no-repeat,#0a111d;}\n.eqhero h1 {font-family:Georgia,serif!important;font-size:clamp(42px,5vw,76px);line-height:1.03;margin:4px 0;color:#f5f5fa;padding:0;}\n.eqhero p {font-size:14px;line-height:1.5;max-width:660px;margin:8px 0;color:#d5deec;}\n.eqhero .eqtag {font-family:Georgia,serif;font-size:21px;font-style:italic;}\n.eqmarket {position:absolute;left:53%;top:24px;background:#0a111dcc;padding:10px 15px;border-left:1px solid #2dd4bf;font-size:14px;line-height:2;}\n.eqsection {font-family:Georgia,serif;font-weight:bold;font-size:21px;border-left:3px solid #a78bfa;padding-left:12px;margin-top:4px;}\n.eqmodule {position:relative;min-height:216px;padding:13px 14px 5px;overflow:hidden;}\n.eqmodule h3 {font-family:Georgia,serif!important;font-size:18px!important;margin:0!important;padding:0!important;}\n.eqmodule p {font-size:13px;line-height:1.45;margin:10px 0;color:#dce5f2;}\n.eqfeatures {display:grid;grid-template-columns:1fr 1fr;gap:6px;font-size:11.5px;line-height:1.35;}\n.eqart {float:right;width:28%;height:54px;object-fit:cover;opacity:.8;margin-left:6px;}\n.st-key-eqcard0,.st-key-eqcard1,.st-key-eqcard2 {background:#101827;border-radius:10px;padding:3px 8px 8px;}\n.st-key-eqcard0 {border:1px solid #2dd4bf;}.st-key-eqcard1 {border:1px solid #a78bfa;}.st-key-eqcard2 {border:1px solid #d6a03c;}\n.st-key-eqcard0 button,.st-key-eqcard1 button,.st-key-eqcard2 button {border-radius:22px!important;min-height:34px!important;}\n.eqcreator {display:flex;align-items:center;gap:20px;padding:12px 18px;border:1px solid #42416b;border-left:4px solid #a78bfa;border-radius:10px;background:linear-gradient(110deg,#17182b,#101e34);font-size:13px;line-height:1.5;}\n@media(max-width:900px){.eqmarket{position:static;width:max-content;margin-top:10px}.eqhero{padding:15px}.eqcreator{flex-wrap:wrap}.eqfeatures{grid-template-columns:1fr}}\n .eqmodule .mod-title {font-family:Georgia,serif!important;font-size:16px!important;} .eqmodule .mod-copy {font-size:13px!important;line-height:1.4!important;margin:9px 0!important;} .creator-box {margin-top:4px!important;padding:12px 18px!important;} .footer-bar {margin-top:5px!important;padding:5px!important;} \n.eqhero {min-height:440px; padding:64px 5%; margin:20px 0 44px; background:#0a111d; isolation:isolate; border-radius:16px; display:flex; flex-direction:column; justify-content:center; align-items:flex-start;}\n.eqhero::before {content:"";position:absolute;inset:0 0 0 48%;background:url(data:image/webp;base64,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) left center/cover no-repeat;transform:scaleX(-1);z-index:-2;}\n.eqhero::after {content:"";position:absolute;inset:0;background:linear-gradient(90deg,#0a111d 38%,#0a111d 48%,rgba(10,17,29,.45) 68%,transparent 95%);z-index:-1;}\n.eqhero h1 {font-size:clamp(58px,7vw,110px);margin:18px 0;}\n.eqhero p {font-size:16px;max-width:49%;line-height:1.8;margin:10px 0;}\n.eqhero .eqtag {font-size:26px;}\n.eqmarket {position:static;margin-top:24px;background:transparent;padding:0 0 0 16px;font-size:14px;}\n.eqsection {font-size:27px;margin-top:18px;margin-bottom:12px;}\n.eqmodule {min-height:300px;padding:24px 18px 12px;display:flex;flex-direction:column;gap:14px;}\n.eqmodule .mod-title {font-size:20px!important;line-height:1.3!important;}\n.eqmodule .mod-copy {font-size:15px!important;line-height:1.75!important;margin:8px 0!important;}\n.eqart {float:none;width:100%;height:100px;object-fit:contain;object-position:right center;margin:0;opacity:.85;}\n.eqfeatures {grid-template-columns:1fr;gap:10px;font-size:14px;}\n.st-key-eqcard0,.st-key-eqcard1,.st-key-eqcard2 {padding:12px 16px 18px;border-radius:16px;}\n.st-key-eqcard0 button,.st-key-eqcard1 button,.st-key-eqcard2 button {min-height:46px!important;}\n.creator-box {margin-top:44px!important;padding:32px!important;}\n.footer-bar {margin-top:24px!important;padding:20px!important;}\n@media(max-width:900px){.eqhero{padding:36px 24px;min-height:380px}.eqhero p{max-width:100%}.eqhero::before{opacity:.25;inset:0}.eqhero::after{background:rgba(10,17,29,.45)}.eqhero .eqtag{font-size:21px}}\n</style>'
EQ_ART = ['UklGRlwFAABXRUJQVlA4IFAFAACQGgCdASpsAEwAPjEUiEKiISEYq8zAIAMEoAzxqu+bRZn7x+FujDQb2mfi/tN7VG3V8wHkvfqr7lv1s9gD9GOtg9B/pW/KZrL4vf+q4vZcv6/zr+pfP74yGGQWXP/PzpjmpMJnQynlegHdayRMuDFA36Eb5u5PahN0K2H0C2yl4iqP9okOA5DSCtLmne9J9cXKgf1bnG56hL/HEecAudmRTq95aqLiYvu840H+o4OqSoaBgJEuJgHJ+zdJsNw+RF7hjfPjKawJxfopkmSRtBwaFZUDqFxf9YSceE2qAAD+/rhw3+EE/btGX/TMrOv25N1U0wxPGiAE5MTp5YPua1ZEUWuD+ml0hW/Mp/Yw5q3TTwKB+iwYRTENY3J7d86qXnfKNGp9FmJy5V4xZ0P8q+wc2WdNrw2MJ6IMA4IfMyV/xpR7nslpBjR0FSJieeYwGLY4Yzh1Kk6VRCu5JO1I3NyQ7D/Ah3avhTBCB/B5Xj9LHrnOj1b7FGszQ/g0ejrBT1rD/27QGHGM1Yae7mxUhnSujfoIdHv0V4+A6dE372HjGdmpwU1Pp8SH467JO4h/Xlrxgbn/zHvL2H9Dnl2KiRKaQl30c6HtXfrSUOE2yz0RfWtl/uf+kdKIPXVFwwDfQq4w0tsokd1ADB2RS53MnTvES55sJBu9BgPTHWXsaO/N/2KWXsxdKXVA8bUZwzxqYINR/jVwRaUImnbKyFC9xKFSmKfg7V2cN5wio2NGID3vf85JQp82ZGpsUD8Yxa8sTPYQvh7VkqIuapLY0S8lT9AD2Udhff/tTAZ7revL3ICO7c8wHvuIiiEPjQ9su2/w4RlYr+2apxTqxaVbz41CsDLZNx0dbA5njbg1bV0MREfnWp1adEP2UUzN8N4g/Vy2Lb5Phbr2Kog/0pBKK2Q042LUoipbfed9rODhhUPiaBYxiU4cMOtK3FhoZZIMHuH7Ni7JfhaeZLOd+ENKF+XO/CIv8xSb33FflXJ6X8H4dbW1L8cpx7RHPSKx7kCZgMWCU8XBTvSteBsvEL8JGLPEwUdIZBz+AQ98+Yt4ZH7o+cJ5XLnE5TjgBId1VEhP/jVgF8uK48l722pAq7KDcMufUw4g0VKeDtYfkZWzairk5iqzAY425ypmehmPvYuObvdS8zS0i2yQ7W3CCZzspIe0XAD/1cfiXsJ17vOPUZMR+ZgKPO0RDl1gGOUGZNjHxrSkIqaF2uxny7rPyiSItLA4ZtMT7Gub7llxgImQm7dGayV8S+Mdl2/c4VoXndnYzhCctLh6gHS89OIZLU7lB7j9BAGQqESbR34hEXAiU5bTCzqy3pb9T7tmpdf1Pefu4pStBgyGo4Yc2BvXvQrVnIUhnBVReiA0r90lRdwG0ZbB/qEzu+kn9RneMhw6cCcc0Ir2E32C3qV8XnYeZ13bytu2J0iBghgp3QPgmL/IF/8QlOko8gz1lqzysbLjs3UVbRWf/ETiEA9QLDbTWHq+T5sMBtD77r5H4s6u9tOjauNhOH/ji9qB0rKcQ7k+8oL9uGhSlGirc0yO7b9ObJ24QOKCIWZgYAvWotMu1qbfJVv6nMd69avj+Q5eyr1/GoLtjbgDz8vmh62f/+PCMJOPAriA1Rtvdnz3XgISvsCijfLmlh6H+4lTWUdAu1/89itGY0Me0lSz2QbGl3aKGQN1+6k5YntZWJBE2Ybu+tuADY7S7wiTVkAOzo3nuBOyClBbBX6J2lAE/KWxSPZwjADG6w4CZOpcvqANGqMIsCe5k1/PhH06d1ntn3TIZ1TttmM63kPQMdJjAqP2ThCjxy0v6jVUYgAA', 'UklGRiwGAABXRUJQVlA4ICAGAADwGACdASqFAEwAPjEWikMiISETmZ18IAMEs4BkwC/WqgH4t6TML/8+Zqe/vELr2L/B/Itvg3If6jxHaVCZz45fpb2Bf5V/Y/+d1/P3J9mn9jTQedBcXOuGpErTB9AdnCdBSbVR8edTvBJysSKcG2gIC/lgmO4VE1I9/TJ/zHISVAA5vXUOUDBINfkcnePr9XGfHrNbtbmAINnr4uuU0bSB9o2gRJdZlpCzXknl/tYyUb+/k2r+Ss0QQrnr5XIUBn4ooBWF/jvF/Wai5iDAKefQAP7+UHf+1PqT6kUREA2SDgAdm+Pea4pB3TcX6ejQ9lvJ4nBk9aOHMvMn1CnojHu8KWLja1tosmVE2+Cn+mt7kkEkvjYfW2AnKK6JvmAYejP9JruCPpPF/zXtEDLvLJP+IOY8XdP0KMTfz3OR7G9vv7byrog//0Fln/6jXDnfJ+/dU/yNj4TCqffRqsrDEjVdjKEH4OzpXSeTxdMqozmKAU76O30k2w06goD0R45Qd05L7lFXhDqnciTZ0iDG37r3Vjb3YS1q/xdfBt9ZqfdQj839mNy64+kIhwC3JcjXTk2cTQNCWQ/GFyfTzHldD/7Xr1YHHmED436BhovpAs7LPFy0D4gZYII2bkTBAyZs/NPdw14b16evx3pJbeb6GoJEG4Nq2o6JDpun4Qd/bMoppAAckbPzWjgQ1sF9g0iQmUVWkYtBtQW9T0kMh/3qLYshe0tAKFjqEzI1O3q7zpy8TDMbAe83KrIMp9UnOqERz0KAFgi2XorUYL/qp1x7G90jWcKYkOF8BZ/shycJmHpEqCUVwN9sNc9/6NkRxX7VbFQlKD0E0Krtq+LFtu35+ajdskSRQepo/SV+7RmXn726z3Xu3E7wp9v+uDxptT6sKTdntfy9JVG6LU1Pv5DVNXKAKJ3ZCY15CL0wl1bbfOKPbqm8WXp7DP0tzrwNje6pVVKiUW4CH62DFd6bB001EcoKZIqAGmALioJ5bQuCStcU4VjpLP0oL6SDa+Oh7e4ZWsFByYfRq7HrNnMG1IjD9blhtyHXEdY9GfUn+w0F9fbq78UhmghYWg2zeLlHeqScyK2K8VOnDB/l/qi0ZXhR0vs6yJ7TZFQ5/e0yu7nzcNBhmNJ7N/BPQG3TOCliFnDb69vwwEztASt7iwgV+88vWlauqqS3PZZmIr2xSl5XtpzXMCgMvQa6JT+CEcMuMMzX8tJhJGmZwDSIf/PecaQqILRxZw9ZjXQEIjCdJw1MrPIM9yaBGuIPNneiHX+h9zUoozGb0T249rHO5EyhVZvERW/ux8iISDUx78umbkkcsLg8yLANt/+Wx4Xp01q6c3LqnUlX38wHmMHzOtqESps1PJ+AEFr/+5EzHLGT/LrFl6Vk9vsIrvyWEY43RaY5uX9sj+3uAzHDnFYK41NxNTWBZ4g1+SSoZ8wfrdrvKbqRxBn12pP8DbHFpnnCMhpYupixmfD6vWrdfg6pGvY3elzo3RbreEGz1Pmd+AR+qXP7k0+HQY2tYaDuLTyNbDfYGHpzB2L4pPpxX92jET97t1njuzaxNxIEj0wx5aM2WBEB/ONPjYgrKGxM0MRpxTgVWVxua/6LxtIjx58BdxLQntiwcXmqIGC8B0suSp3JJaLZO8PyXsGVX/mbwKEZJlqBvtX5mXc91PVT0xkC2GI+KJ6y1Inh5WObFKfTWM33WREkfk9f9Bj+o/d46qjc7mdXcK7uKYJ0PC9f10vdH8wHsh/2OTcoX8F5FoKDKCtWuAQ19vOiswwcCTNrqk7vadKsQ+TD5iRuma8R8SAr4ZmgHf4/U4xLVHsixi/HH0vCjMUBOaCysCzgztoLRhnI2tPmugcFwJe0rfZO02h1VUbRm64PoNRPP0+TVHDk/zhDGExWKzZdLGkdmI5bxyOKuPulTRjb9/Bq8z1lMCuL3szPraaQ8Sq3OwqhaDzWfFeEG+1Im3mZWiFd+dbGJ6yVjJYWdM5mshHPFUjmX/Mb4z40bNHJlFTLpUrS3Z/Veu8kAUFjBWzEQ8VcUWWWRo8CofP0GZb6pK3WBj53i5ZV0X3hpFQ6d2GYjLbxX9uqHP2q86A/PyAAAA==', 'UklGRnIJAABXRUJQVlA4IGYJAAAQKACdASqWAEwAPjEUiUKiISEWu23IIAMEsYbYAsG5wHdDQKMunHlfj6EFWFv1E92O258wH7O+r16Lv7r6gH9Q6hr0K/Nl/6v7nfCP+5X7Ze1JdAOlu85+zO7NajXXX+L8JLwL3iX8v/wvAh5/5gXsB9P/zf9T5Ee9D/Ov816t/67wKfBPYA/mH9z89n/J+7r2cfRH+0/xP5J/YH/L/6P/tPuT+bT1z/tL7Kv7VJPmRmRQL/i7EpugljDFB8RpxSjhnoLj9mHKFPghyOLAlhWfigYQz5PGO0EzIi6j3g2dZuCiTY4B49Vujgswva6ZnZ8jQBgmKt/iv/lngnaS1SdK9XOg3agblqcZuN+M5ivFfLjiwjgGI652JbbmWoLVNbhrXLl4SZF2xQ20LypT7h/nell8fBkKBR2ZXygsRCpR6MmpKHDOS3vg0AD+/nC45XocOF0Vsh+GlRcKuGPIBSpqSXVkA0k2GJuwNvKGEBM6TC7zhuNy0CE14+yBZsz3+GfPso/QCm1+yYQjrPXezlcZAAIlfOzXVvZlRNYATPT1dvfM/P8Hdwc3QK9YGLVI+M/4WUzGKwnkUTgJ9rOxObCt00f6gotxF8lzxh/5XHW5m5hffUmD67dZuyur2r/wtkuDb/qjdpEqzAfRx0WOqsmVirpXSAsj7OUNoy4cnuc4sp6Fb0kQ+9AYR74c7cU4twXDaWX+ssrXWuAxYzqAprLT9+nMJ/f0wCDdwzxui29Uos0Pcky7qvt8M6odavclI1PUPbjQ8v5uPygSQaCf7iiZ43EAZ5TI//X1awn7S5B3ff1WsH5cUqVzXVpJHn14/6NKsYUDErkffLtHbsT9H+w2KF4bYdIIcgN0cvYmPTrXXoJnn+AicbCIeVmXu+uwWP0Pz0dN+ys+aOlhVZUbCcTMES+8cov0RsWiibgdR+N0MEgmnQnVwV75S+ivaqf5MJNZ5yY41LPY/a6sgLH5z1S0fGSO76VRbUrefhcOOa6Gp4TEVzze1ovZbfHoFrxDqu9mmS/dbX1QXB/qScsJgsrzeb2fFWI6YTQ6iTM7ORjj7e7VStjva4htstoNMd7r60+N2/lXU8eD43kxaXspL8Xc38bb0JSJvGdGdC1Gr7dfOzAD494ABcoyseCnaciXcORvso0libbPG01XkFHrGZvqMVHbvBu5CrvY1tiljxWa8nPeNY1s2RX8M++Cj/lX87mfgK8OMthQ+uqrUAA8r8GcY7tmuhxg3mNL9evYgQPXEgoVy2+lBn0mf1CsK8wDdM68v/wn+eIGxeD5QtZQSrPhOmBIBEknSvbd2QhqkdysBrQ5W0DdTePZexOBTk4RIiNuKRfJ6bflXjifMKy6LzDqJCb2Z9tXG1GVZAf4xAM3L0b/WDaLpe9OeQ1ZYGV2605l42CzA6Aamz1Nw/CpaXDvbFaxdiiL1lzFtccTz30MNfE9ueJjrm0ZhCIGJfyhppr/kJjfjhg8otbMPME8jgo1AV8XSZb02aKgqJ7roq5L5rjEajAq+gi4EN/zQKgqbxyT52wjgfKc/sKD7UpLr1QHc8rchXUjXiLK0b5MJPKotmzNsdRqrqqi+L9L7nttPZzGNMyc1KL4IwPejlf+rzAD8hjJ/pn8/UtvUFFDDciJb0P55ZLvXTXfEyh2BbSaU2HJHiNLQ9UpBc3Bs2ef16l6NK10tyWMUtulq/zdxKqxytA8JQ+GwmVTIHH0CBZD7Btt/fuq9GjVClZK9nuBNLp3TMbhiNC3NAGmpB6VO3msYRnOmuuik+6ViIdA2ra9F324zc9u/Hb5bPHuKne5d2RRCOR4F1Nl7K/oG1x4gLpPpwBnWZCWZSNddYaxIWz/wg+GtHbXZxyWS8IVbVFyxYTMdFFf/A7b+5KbfonOtGdvDTbiQlTwX9OoSXoeRTmgOAeXJKm97aX6BTvLfGyOaNDiJ5+negcosVDrg/nzlQ0vRSrQ/iBeoKi0xEP4p8Is42wvJylxUVUK3TJBttnZpLeX4/tM/7zitxu634Iw49OXQFdllX/zcpbi7+01CLFtRQgOl++5qdV1apxobE5uZX2vTUev9xkzpURWe+TUt3TklxGzDOzueLvRSHh6Rm6wTG8rL6pPlNFSMiU/OpWWLJs2MZU6Cs54qtH9eFNVnKjj5LWlQUVbn+Ao/nWSSStQX+BnghRFqpT0PnMGnVZBqqR0RPRBt4V4qlwohgnVmKh22LD/IV2NvYDLucW+Yb3glZ/DPeyWRIGR4veoUXg6LLUuBT67wy5deY+Gg8m1Sx718cfD8PL7LR7toJe6+kKN/yIy3ed4iYWBXUHh/wzUp51hkTH4D1f81zawTHqBJ6yujzoKsmMiN4m8ekx+Y4CXPHA70vWEwuYKLkw7xjx7VrrBZFWuy6pTqVFdWGVo4oAC/+vXpdSQX7hdD5mOmqfg0zoR3HVt/4XOWiQsbpggI/9bP61bnuzLHflYGUUx8XAsFALYVzmVzWNw8Wc/9WWSi7kTKEw6cslGFB4nlRHakX4vBPQC4lYvq+rG6lQ6HcBq8mW2kSBvnEMUeddfSS6iJgLxE4ISPoJ0CqFFn1uYZ9kTllnIFolTfnFb0qrNDbN4gTtzXGz2MEsl8Nz7L0uGbFCF54Yz8p0BHGlcmEMDTfQEeqOslZxYP4UngGW0hAE2+vKJAiwiAEYXk1xae2CKOOmvuq8daPDn6W4NqevD8lqpNvIwZOXDA5D6/PZrviazCTKvHrr7xxKHiegJSpbtEwoScHqX2G5z6vQeFuON7pweq5BObnFsGFfx0dODgD7LhO26KQli2yOZIwoQv655Uk9GwNC0q35MuYiBZTiKHwJExsXTVKbgXLk5tSEO8uAN54yJEMT3jQTr1CJLRXYJ5sibjJYXyqJLgMsz+F+uXxSzF4Sy8Oxzt3vu7vTuG1jdS/iHK2XCCDRJqvwJX8BXAoLLJTqif/cYLVHDL6vJcTfDbT9S76FRYdkkgJyG6qgAqdTnmNj7JzD0u3XHO4cKlmkekfKDsTj3SK1O/j0CbIVwH9mhycfTMi2shnUoeqSurcDsBClFps+cnJnvp+eO7qTeNePTkS2saW+xlecg0ElK8V0GD/081vpRXbWz2t/0+PF7aD5mPYFLLEu7zhOEa2UJBBNBQXxESPpW2JpCk8UaJXRTC3JviGXvsOp9AieHmazgnNbKeDzTAlK9VhHJZKBS1hQgAAA=']

def render_top_navbar():
  st.markdown(EQ_STYLE, unsafe_allow_html=True)
  with st.container(key="equitas_nav"):
    cols = st.columns([1.5,1,1,1,1.2])
    with cols[0]:
      st.markdown('<div style="font:bold 24px Georgia;color:#a78bfa">EQUITAS</div><div style="font-size:10px;color:#aab8cc">EQUITY INTELLIGENCE PLATFORM</div>', unsafe_allow_html=True)
    for idx, name in enumerate(PAGES):
      with cols[idx+1]:
        if st.button(name, key=f"top_nav_{idx}", type="primary" if st.session_state.active_page == name else "secondary", use_container_width=True):
          st.session_state.active_page = name
          st.rerun()

def render_inline_stock_picker(key_prefix: str) -> tuple[str, str, dict]:
  p_col1, p_col2, p_col3 = st.columns([2.0, 1.6, 1.4])
  curr_idx = (
      available_tickers.index(st.session_state.active_ticker)
      if st.session_state.active_ticker in available_tickers
      else 0
  )
  with p_col1:
    chosen_dd = st.selectbox(
        "Choose NSE Stock",
        available_tickers,
        index=curr_idx,
        key=f"{key_prefix}_dd",
    )
  with p_col2:
    custom_in = (
        st.text_input(
            "Or Type Any NSE Ticker (e.g. SUNPHARMA.NS)",
            "",
            key=f"{key_prefix}_txt",
        )
        .strip()
        .upper()
    )
  resolved = custom_in if custom_in else chosen_dd
  st.session_state.active_ticker = resolved
  cal_obj = trained_tickers.get(resolved, {})
  sec_sym = cal_obj.get("sector") or DEFAULT_SECTOR_MAP.get(resolved, "^NSEI")
  with p_col3:
    badge = (
        "Calibrated Model" if bool(cal_obj) else "Live Dynamic Calibration"
    )
    st.markdown(
        f"""
        <div style="padding-top:26px; font-size:0.88rem; color:#94a3b8;">
          Benchmark: <b style="color:#f8fafc;">{sec_sym}</b> &nbsp;•&nbsp; <span style="color:#2dd4bf;">{badge}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
  return resolved, sec_sym, cal_obj


def render_home_page():
  bench = fetch_benchmark_snapshot()
  n_val = bench["nifty"]["val"]
  n_chg = bench["nifty"]["chg"]
  s_val = bench["sensex"]["val"]
  s_chg = bench["sensex"]["chg"]

  n_cls = "index-pos" if n_chg >= 0 else "index-neg"
  s_cls = "index-pos" if s_chg >= 0 else "index-neg"
  n_arrow = "▲" if n_chg >= 0 else "▼"
  s_arrow = "▲" if s_chg >= 0 else "▼"

  st.markdown(f'<div class="eqhero"><div style="color:#2dd4bf;letter-spacing:2px;font-size:11px">EQUITY INTELLIGENCE PLATFORM</div><h1><span style="color:#a78bfa">EQUI</span><span style="color:#2dd4bf">TAS</span></h1><p class="eqtag">Understand. Analyse. Anticipate.</p><p>A unified analytical platform designed to explore Indian equities through financial statement analysis, market behaviour, quantitative modelling and forward looking risk assessment.</p><p>₹ Indian Equity Markets &nbsp; | &nbsp; Quantitative Research &nbsp; | &nbsp; Financial Intelligence</p><div class="eqmarket">NIFTY 50 &nbsp; {n_val:,.2f} &nbsp; <span class="{n_cls}">{n_arrow} {n_chg:+.2f}%</span><br>SENSEX &nbsp; {s_val:,.2f} &nbsp; <span class="{s_cls}">{s_arrow} {s_chg:+.2f}%</span></div></div>', unsafe_allow_html=True)
  st.markdown('<div class="eqsection">EXPLORE THE ANALYTICAL SUITE</div><div style="font:italic 14px Georgia;color:#cbd5e1;margin:4px 0">Three integrated environments. One comprehensive approach to equity research.</div>', unsafe_allow_html=True)

  c1, c2, c3 = st.columns(3, gap="medium")

  with c1, st.container(key="eqcard0"):
    st.markdown(
        f"""
        <div class="eqmodule"><img class="eqart" src="data:image/webp;base64,{EQ_ART[0]}" alt="Illustrative chart">
          <div style="display:flex; align-items:center; gap:12px;">
            <div style="background:rgba(45,212,191,0.16); border:1px solid rgba(45,212,191,0.4); border-radius:10px; padding:8px 11px; font-size:1.25rem;">📈</div>
            <div>
              <div class="mod-title">01. COMPANY INTELLIGENCE</div>
              <div class="mod-sub-teal">Complete Equity Research Workspace</div>
            </div>
          </div>
          <div class="mod-copy">
            Understand a company through its market performance, valuation and financial health.
          </div>
          <div class="eqfeatures">
            <div><span style="color:#2dd4bf;">✔</span> Real Time Price Analysis</div>
            <div><span style="color:#2dd4bf;">✔</span> P/E and Valuation Analysis</div>
            <div><span style="color:#2dd4bf;">✔</span> Financial Statements and Dividends</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if st.button(
        "Launch Equity Research  →",
        key="cta_s360",
        use_container_width=True,
        type="secondary",
    ):
      st.session_state.active_page = "Equity Research"
      st.rerun()

  with c2, st.container(key="eqcard1"):
    st.markdown(
        f"""
        <div class="eqmodule"><img class="eqart" src="data:image/webp;base64,{EQ_ART[1]}" alt="Illustrative chart">
          <div style="display:flex; align-items:center; gap:12px;">
            <div style="background:rgba(167,139,250,0.16); border:1px solid rgba(167,139,250,0.42); border-radius:10px; padding:8px 11px; font-size:1.25rem;">📉</div>
            <div>
              <div class="mod-title">02. MARKET REGIME ENGINE</div>
              <div class="mod-sub-purple">Quantitative Regime Intelligence</div>
            </div>
          </div>
          <div class="mod-copy">
            Explore market uncertainty through historical forecast audits and probabilistic simulations.
          </div>
          <div class="eqfeatures">
            <div><span style="color:#a78bfa;">✔</span> Real Time Market Movement</div>
            <div><span style="color:#a78bfa;">✔</span> Historical Prediction Audit</div>
            <div><span style="color:#a78bfa;">✔</span> Monte Carlo Forecasts</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if st.button(
        "Launch Regime Intelligence  →",
        key="cta_og",
        use_container_width=True,
        type="secondary",
    ):
      st.session_state.active_page = "Regime Intelligence"
      st.rerun()

  with c3, st.container(key="eqcard2"):
    st.markdown(
        f"""
        <div class="eqmodule"><img class="eqart" src="data:image/webp;base64,{EQ_ART[2]}" alt="Illustrative chart">
          <div style="display:flex; align-items:center; gap:12px;">
            <div style="background:rgba(245,158,11,0.16); border:1px solid rgba(245,158,11,0.4); border-radius:10px; padding:8px 11px; font-size:1.25rem;">⚖️</div>
            <div>
              <div class="mod-title">03. EQUITY COMPARATOR</div>
              <div class="mod-sub-amber">Comparative Equity Analytics</div>
            </div>
          </div>
          <div class="mod-copy">
            Compare companies on a consistent basis, from historical returns to future scenarios.
          </div>
          <div class="eqfeatures">
            <div><span style="color:#fbbf24;">✔</span> Multi Stock Benchmarking</div>
            <div><span style="color:#fbbf24;">✔</span> Historical Performance</div>
            <div><span style="color:#fbbf24;">✔</span> Forward Forecasts</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if st.button(
        "Launch Comparative Analytics  →",
        key="cta_comp",
        use_container_width=True,
        type="secondary",
    ):
      st.session_state.active_page = "Comparative Analytics"
      st.rerun()

  avatar_html = '<div class="creator-avatar">DP</div>'
  for img_name in ["creator.jpg", "creator.png", "profile.jpg", "profile.png"]:
    img_p = Path(img_name)
    if img_p.exists():
      try:
        b64 = base64.b64encode(img_p.read_bytes()).decode("utf-8")
        mime = "image/png" if img_name.endswith(".png") else "image/jpeg"
        avatar_html = f'<img src="data:{mime};base64,{b64}" style="width:58px; height:58px; border-radius:50%; object-fit:cover; border:2px solid rgba(167,139,250,0.7);" />'
        break
      except Exception:
        pass

  st.markdown(
      f"""
      <div class="creator-box">
        <div style="font-size:0.95rem; font-weight:800; color:#f8fafc; letter-spacing:0.03em; margin-bottom:12px;">
          THE THINKING BEHIND EQUITAS
        </div>
        <div style="display:flex; gap:24px; align-items:center; flex-wrap:wrap;">
          <div style="display:flex; gap:14px; align-items:center; min-width:270px;">
            {avatar_html}
            <div>
              <div style="font-size:1.1rem; font-weight:700; color:#f8fafc;">Drishti Poddar</div>
              <div style="font-style:italic; font-size:0.86rem; color:#94a3b8; line-height:1.35;">
                Undergraduate student pursuing a BBA in Finance and Marketing Analytics at Christ University, Bengaluru.
              </div>
            </div>
          </div>
          <div style="border-left:1px solid rgba(148,163,184,0.22); padding-left:20px; max-width:680px; color:#cbd5e1; font-size:0.9rem; line-height:1.5;">
            Interested in financial modelling, equity research, market analytics and the application of quantitative methods to investment analysis.
            EQUITAS was developed as an exploration of how financial data, statistical modelling and interactive technology can come together to create an institutional-grade equity intelligence platform.
          </div>
        </div>
      </div>
      <div class="footer-bar">
        EQUITAS &nbsp;|&nbsp; EQUITY INTELLIGENCE PLATFORM &nbsp;|&nbsp; Understand. Analyse. Anticipate. &nbsp;•&nbsp; Created by Drishti Poddar.
      </div>
      """,
      unsafe_allow_html=True,
  )
  # ==============================================================================
# EQUITAS COMPANY RESEARCH WORKSPACE (EQUITY RESEARCH)
# ==============================================================================
def _fmt_inr_cr(val: float | None) -> str:
  if val is None or (isinstance(val, float) and np.isnan(val)):
    return "Unavailable"
  return f"₹{float(val) / 1e7:,.2f} Cr"


def _fmt_num(
    val: float | None, suffix: str = "", prefix: str = "", dec: int = 2
) -> str:
  if val is None or (isinstance(val, float) and np.isnan(val)):
    return "Unavailable"
  return f"{prefix}{float(val):,.{dec}f}{suffix}"


def _fmt_pct_ratio(val: float | None, already_pct: bool = False) -> str:
  if val is None or (isinstance(val, float) and np.isnan(val)):
    return "Unavailable"
  num = float(val) if already_pct else float(val) * 100.0
  return f"{num:.2f}%"


def _build_formatted_statement_table(
    stmt: pd.DataFrame, max_rows: int = 28
) -> pd.DataFrame:
  if stmt is None or stmt.empty:
    return pd.DataFrame()
  df = stmt.iloc[:max_rows, :5].copy()
  col_dates = [str(c)[:10] for c in df.columns]
  df.columns = col_dates
  out = pd.DataFrame(index=df.index)
  out.index.name = "Line Item (₹ Crores)"
  for col in col_dates:
    out[col] = df[col].apply(
        lambda x: round(float(x) / 1e7, 2) if pd.notna(x) else np.nan
    )
  if len(col_dates) >= 2:
    latest_c, prev_c = col_dates[0], col_dates[1]
    growth_vals = []
    for idx in out.index:
      v0, v1 = out.loc[idx, latest_c], out.loc[idx, prev_c]
      if pd.notna(v0) and pd.notna(v1) and abs(v1) > 1e-6:
        growth_vals.append(round(((v0 - v1) / abs(v1)) * 100.0, 2))
      else:
        growth_vals.append(np.nan)
    out["YoY / QoQ (%)"] = growth_vals
  return out


def render_stock_deep_dive_page():
  # --- 1. TOP COMPANY SEARCH & AUTOCOMPLETE BAR ---
  search_options = []
  option_to_ticker = {}
  for sym in available_tickers:
    co_label = COMPANY_DIRECTORY.get(sym, sym.replace(".NS", ""))
    disp = f"{co_label}  —  {sym}"
    search_options.append(disp)
    option_to_ticker[disp] = sym

  curr_sym = st.session_state.active_ticker
  curr_disp = next(
      (k for k, v in option_to_ticker.items() if v == curr_sym),
      search_options[0],
  )

  sc_col1, sc_col2, sc_col3 = st.columns([2.5, 1.5, 1.0])
  with sc_col1:
    selected_disp = st.selectbox(
        "Search Indian Listed Company (Type Name or NSE/BSE Symbol)",
        options=search_options,
        index=search_options.index(curr_disp)
        if curr_disp in search_options
        else 0,
        key="crw_company_search_dd",
    )
  with sc_col2:
    direct_ticker_input = (
        st.text_input(
            "Direct NSE / BSE Symbol Lookup",
            "",
            placeholder="e.g. TATAMOTORS.NS or RELIANCE.BO",
            key="crw_direct_ticker",
        )
        .strip()
        .upper()
    )
  with sc_col3:
    st.markdown("<div style='padding-top: 28px;'></div>", unsafe_allow_html=True)
    if st.button(
        "Refresh Live Data", key="crw_refresh_btn", use_container_width=True
    ):
      st.cache_data.clear()
      st.rerun()

  ticker = (
      direct_ticker_input
      if direct_ticker_input
      else option_to_ticker.get(selected_disp, curr_sym)
  )
  if "." not in ticker and not ticker.startswith("^"):
    ticker = f"{ticker}.NS"
  st.session_state.active_ticker = ticker

  cal = trained_tickers.get(ticker, {})
  sector_bench = cal.get("sector") or DEFAULT_SECTOR_MAP.get(ticker, "^NSEI")

  ohlcv_max = fetch_ohlcv_history(ticker, period="max")
  clean_panel = load_history_panel(ticker, sector_bench)
  fund_pack = fetch_stock_deep_fundamentals(ticker)
  info = fund_pack["info"]
  div_s = fund_pack["dividends"]
  inc_ann = fund_pack["income_stmt"]
  inc_qtr = fund_pack["quarterly_income_stmt"]
  bs_ann = fund_pack["balance_sheet"]
  bs_qtr = fund_pack["quarterly_balance_sheet"]
  cf_ann = fund_pack["cashflow"]
  cf_qtr = fund_pack["quarterly_cashflow"]
  cal_events_df = fund_pack["calendar"]

  fallback_spot = (
      float(ohlcv_max["Close"].iloc[-1])
      if not ohlcv_max.empty
      else float(clean_panel["stock"].iloc[-1])
  )
  spot = fetch_live_spot(ticker, fallback_spot)

  prev_close = info.get("previousClose") or info.get("regularMarketPreviousClose")
  if prev_close is None and len(ohlcv_max) >= 2:
    prev_close = float(ohlcv_max["Close"].iloc[-2])
  elif prev_close is None and len(clean_panel) >= 2:
    prev_close = float(clean_panel["stock"].iloc[-2])

  if prev_close is not None and float(prev_close) > 0:
    day_chg = spot - float(prev_close)
    day_chg_pct = (day_chg / float(prev_close)) * 100.0
  else:
    day_chg = 0.0
    day_chg_pct = 0.0

  wk52_high = info.get("fiftyTwoWeekHigh")
  wk52_low = info.get("fiftyTwoWeekLow")
  if (wk52_high is None or wk52_low is None) and not ohlcv_max.empty:
    tail_252 = ohlcv_max.tail(252)
    wk52_high = float(tail_252["High"].max())
    wk52_low = float(tail_252["Low"].min())

  range_pos_pct = 50.0
  if (
      wk52_high is not None
      and wk52_low is not None
      and float(wk52_high) > float(wk52_low)
  ):
    range_pos_pct = float(
        np.clip(
            ((spot - float(wk52_low)) / (float(wk52_high) - float(wk52_low)))
            * 100.0,
            2.0,
            98.0,
        )
    )

  company_name = (
      info.get("longName")
      or info.get("shortName")
      or COMPANY_DIRECTORY.get(ticker, ticker.replace(".NS", ""))
  )
  sector_name = info.get("sector") or "Indian Listed Equity"
  industry_name = info.get("industry") or "Capital Markets"
  exchange_code = (
      "NSE"
      if ticker.endswith(".NS")
      else ("BSE" if ticker.endswith(".BO") else "INDIA")
  )
  base_sym = ticker.replace(".NS", "").replace(".BO", "")
  long_summary = info.get("longBusinessSummary") or (
      f"{company_name} ({ticker}) is listed on the National Stock Exchange of India. "
      f"Detailed business segment filings from Yahoo Finance are currently limited for this symbol."
  )
  short_summary = (
      long_summary[:240].rsplit(" ", 1)[0] + "..."
      if len(long_summary) > 240
      else long_summary
  )

  website_url = info.get("website", "")
  initials = ("".join(w[0] for w in company_name.split()[:2] if w).upper() or base_sym[:2])
  # Reliable monogram; no external logo service or inline JavaScript required.
  logo_html = f'<div class="crw-logo-fallback">{escape(initials)}</div>'

  mkt_cap = info.get("marketCap")
  ent_val = info.get("enterpriseValue")
  pe_trailing = info.get("trailingPE")
  pe_forward = info.get("forwardPE")
  pb_ratio = info.get("priceToBook")
  ev_ebitda = info.get("enterpriseToEbitda")
  price_to_sales = info.get("priceToSalesTrailing12Months")
  peg_ratio = info.get("pegRatio")
  eps_trailing = info.get("trailingEps")
  div_yield = info.get("dividendYield")
  roe_val = info.get("returnOnEquity")

  ebit_latest = _get_latest_val(inc_ann, ["EBIT", "Operating Income"])
  tot_assets_latest = _get_latest_val(bs_ann, ["Total Assets"])
  curr_liab_latest = _get_latest_val(
      bs_ann, ["Current Liabilities", "Total Current Liabilities"]
  )
  roce_val = None
  if (
      ebit_latest is not None
      and tot_assets_latest is not None
      and curr_liab_latest is not None
  ):
    cap_employed = tot_assets_latest - curr_liab_latest
    if cap_employed > 0:
      roce_val = ebit_latest / cap_employed

  delta_cls = "crw-delta-pos" if day_chg >= 0 else "crw-delta-neg"
  delta_arrow = "▲" if day_chg >= 0 else "▼"

  # --- 2. COMPANY IDENTITY HEADER ---
  st.markdown(
      f"""
      <div class="crw-header">
        <div class="crw-top-grid">
          <div class="crw-identity">
            <div class="crw-logo-box">{logo_html}</div>
            <div>
              <h1 class="crw-co-name">{escape(str(company_name))}</h1>
              <div class="crw-badges">
                <span class="crw-badge-ticker">{escape(str(exchange_code))}: {escape(str(ticker))}</span>
                <span class="crw-badge-bse">BSE Alt: {escape(str(base_sym))}.BO</span>
                <span class="crw-badge-sector">{escape(str(sector_name))} &nbsp;•&nbsp; {escape(str(industry_name))}</span>
              </div>
              <div class="crw-short-desc">{escape(str(short_summary))}</div>
            </div>
          </div>
          <div class="crw-quote-block">
            <div class="crw-price-main">₹{spot:,.2f}</div>
            <div class="{delta_cls}">{delta_arrow} ₹{abs(day_chg):,.2f} ({day_chg_pct:+.2f}%) Today</div>
            <div class="crw-sub-pills">
              <span>MCap: <b style="color:#f8fafc;">{_fmt_inr_cr(mkt_cap)}</b></span>
              <span>P/E: <b style="color:#f8fafc;">{_fmt_num(pe_trailing, 'x')}</b></span>
              <span>P/B: <b style="color:#f8fafc;">{_fmt_num(pb_ratio, 'x')}</b></span>
            </div>
            <div class="crw-range-wrap">
              <div class="crw-range-labels">
                <span>52W Low: {_fmt_num(wk52_low, '', '₹')}</span>
                <span>52W Range</span>
                <span>52W High: {_fmt_num(wk52_high, '', '₹')}</span>
              </div>
              <div class="crw-range-track">
                <div class="crw-range-dot" style="left:{range_pos_pct:.1f}%;"></div>
              </div>
            </div>
          </div>
        </div>
      </div>
      """,
      unsafe_allow_html=True,
  )

  # --- 3. MARKET SNAPSHOT (8 HORIZONTAL METRICS WITH TOOLTIPS) ---
  snap_items = [
      (
          "Market Cap",
          _fmt_inr_cr(mkt_cap),
          "Total equity market value (Current Share Price × Total Outstanding Shares).",
      ),
      (
          "Enterprise Value",
          _fmt_inr_cr(ent_val),
          "Total firm value including debt and minority interest, minus cash & equivalents.",
      ),
      (
          "P/E Ratio",
          _fmt_num(pe_trailing, "x"),
          "Trailing 12-month Price-to-Earnings ratio (Market Price / Trailing EPS).",
      ),
      (
          "P/B Ratio",
          _fmt_num(pb_ratio, "x"),
          "Price-to-Book ratio comparing market capitalization to net book value of equity.",
      ),
      (
          "Trailing EPS",
          _fmt_num(eps_trailing, "", "₹"),
          "Trailing 12-month Diluted Earnings Per Share attributable to shareholders.",
      ),
      (
          "Dividend Yield",
          _fmt_pct_ratio(div_yield, already_pct=False),
          "Annualized dividend per share expressed as a percentage of current share price.",
      ),
      (
          "ROE",
          _fmt_pct_ratio(roe_val, already_pct=False),
          "Return on Equity: Net Income divided by Average Shareholders' Equity.",
      ),
      (
          "ROCE (Calc)",
          _fmt_pct_ratio(roce_val, already_pct=False),
          "Return on Capital Employed: EBIT / (Total Assets − Current Liabilities).",
      ),
  ]
  snap_cells_html = "".join(
      f'<div class="crw-snap-cell" title="{escape(str(tip), quote=True)}">'
      f'<div class="crw-snap-lbl"><span>{escape(str(lbl))}</span>'
      '<span class="crw-info-icon">i</span></div>'
      f'<div class="crw-snap-val">{escape(str(val))}</div></div>'
      for lbl, val, tip in snap_items
  )
  st.markdown(
      f'<div class="crw-snapshot-grid">{snap_cells_html}</div>',
      unsafe_allow_html=True,
  )

  # --- 4. STICKY WORKSPACE SECTION NAVIGATION ---
  st.markdown(
      f"""
      <div class="crw-sticky-nav">
        <div class="crw-nav-links">
          <a class="crw-nav-link" href="#sec-overview">Overview</a>
          <a class="crw-nav-link" href="#sec-chart">Price Chart</a>
          <a class="crw-nav-link" href="#sec-financials">Financials</a>
          <a class="crw-nav-link" href="#sec-valuation">Valuation</a>
          <a class="crw-nav-link" href="#sec-profitability">Profitability</a>
          <a class="crw-nav-link" href="#sec-dividends">Dividends</a>
          <a class="crw-nav-link" href="#sec-technicals">Technicals</a>
          <a class="crw-nav-link" href="#sec-risk">Risk</a>
          <a class="crw-nav-link" href="#sec-news">News</a>
        </div>
        <div style="font-size:0.76rem; color:#64748b;">
          EQUITAS Research Terminal &nbsp;•&nbsp; Source: Yahoo Finance / NSE &nbsp;•&nbsp; {time.strftime("%H:%M:%S IST")}
        </div>
      </div>
      """,
      unsafe_allow_html=True,
  )

  # --- SECTION A: EXPANDABLE COMPANY OVERVIEW ---
  st.markdown('<div id="sec-overview"></div>', unsafe_allow_html=True)
  with st.expander(
      f"Company Overview & Operating Profile — {company_name}", expanded=False
  ):
    ov_c1, ov_c2 = st.columns([2.2, 1.0])
    with ov_c1:
      st.markdown("**Business Model & Operations**")
      st.write(long_summary)
    with ov_c2:
      hq_parts = [
          p
          for p in [info.get("city"), info.get("state"), info.get("country")]
          if p
      ]
      hq_str = ", ".join(hq_parts) if hq_parts else "India"
      emp_cnt = info.get("fullTimeEmployees")
      ov_meta = pd.DataFrame({
          "Attribute": [
              "Sector",
              "Industry",
              "Benchmark Index",
              "Headquarters",
              "Full-Time Employees",
              "Corporate Website",
          ],
          "Details": [
              sector_name,
              industry_name,
              sector_bench,
              hq_str,
              f"{int(emp_cnt):,}" if emp_cnt is not None else "Unavailable",
              website_url if website_url else "Unavailable",
          ],
      })
      st.dataframe(ov_meta, hide_index=True, use_container_width=True)

  # --- SECTION B: INTERACTIVE STOCK PERFORMANCE CHART ---
  st.markdown('<div id="sec-chart"></div>', unsafe_allow_html=True)
  st.markdown(
      """
      <div class="crw-sec-heading">Interactive Stock Price &amp; Performance Workspace</div>
      <div class="crw-sec-sub">Multi-timeframe Candlestick &amp; Line terminal with moving average overlays, volume bars, and return attribution</div>
      """,
      unsafe_allow_html=True,
  )

  ctrl_1, ctrl_2, ctrl_3, ctrl_4 = st.columns([1.2, 1.2, 2.0, 1.6])
  with ctrl_1:
    chart_type = st.radio(
        "Chart Style",
        ["Candlestick", "Line"],
        horizontal=True,
        key="dd_chart_style_radio",
    )
  with ctrl_2:
    bar_interval = st.selectbox(
        "Bar Frequency",
        ["Daily", "Weekly", "Monthly"],
        index=0,
        key="dd_bar_freq_sel",
    )
  with ctrl_3:
    tf_choice = st.radio(
        "Timeframe",
        ["1M", "3M", "6M", "1Y", "3Y", "5Y", "MAX"],
        index=3,
        horizontal=True,
        key="dd_tf_radio",
    )
  with ctrl_4:
    ma_overlays = st.multiselect(
        "Moving Averages",
        ["20 SMA", "50 SMA", "200 SMA"],
        default=["20 SMA", "50 SMA"],
        key="dd_chart_ma_sel",
    )

  chart_col, perf_col = st.columns([2.7, 1.0])

  if ohlcv_max.empty:
    with chart_col:
      st.warning(
          f"Historical OHLCV market data is currently unavailable for {ticker}."
      )
  else:
    df_c = ohlcv_max.copy()
    if bar_interval == "Weekly":
      df_c = (
          df_c.resample("W-FRI")
          .agg({
              "Open": "first",
              "High": "max",
              "Low": "min",
              "Close": "last",
              "Volume": "sum",
          })
          .dropna()
      )
    elif bar_interval == "Monthly":
      df_c = (
          df_c.resample("ME")
          .agg({
              "Open": "first",
              "High": "max",
              "Low": "min",
              "Close": "last",
              "Volume": "sum",
          })
          .dropna()
      )

    df_c["MA20"] = df_c["Close"].rolling(20).mean()
    df_c["MA50"] = df_c["Close"].rolling(50).mean()
    df_c["MA200"] = df_c["Close"].rolling(200).mean()

    end_dt = df_c.index[-1]
    tf_offsets = {
        "1M": pd.DateOffset(months=1),
        "3M": pd.DateOffset(months=3),
        "6M": pd.DateOffset(months=6),
        "1Y": pd.DateOffset(years=1),
        "3Y": pd.DateOffset(years=3),
        "5Y": pd.DateOffset(years=5),
    }
    if tf_choice in tf_offsets:
      df_view = df_c[df_c.index >= (end_dt - tf_offsets[tf_choice])]
    else:
      df_view = df_c

    if df_view.empty:
      df_view = df_c.tail(60)

    with chart_col:
      main_fig = make_subplots(
          rows=2,
          cols=1,
          shared_xaxes=True,
          vertical_spacing=0.04,
          row_heights=[0.76, 0.24],
      )

      if chart_type == "Candlestick":
        main_fig.add_trace(
            go.Candlestick(
                x=df_view.index,
                open=df_view["Open"],
                high=df_view["High"],
                low=df_view["Low"],
                close=df_view["Close"],
                increasing_line_color="#10b981",
                decreasing_line_color="#f43f5e",
                increasing_fillcolor="#10b981",
                decreasing_fillcolor="#f43f5e",
                name=ticker,
            ),
            row=1,
            col=1,
        )
      else:
        main_fig.add_trace(
            go.Scatter(
                x=df_view.index,
                y=df_view["Close"],
                mode="lines",
                line=dict(color="#2dd4bf", width=2.3),
                fill="tozeroy",
                fillcolor="rgba(45, 212, 191, 0.08)",
                customdata=np.stack(
                    [
                        df_view["Open"],
                        df_view["High"],
                        df_view["Low"],
                        df_view["Volume"],
                    ],
                    axis=-1,
                ),
                hovertemplate=(
                    "<b>%{x|%Y-%m-%d}</b><br>"
                    "Close: ₹%{y:,.2f}<br>"
                    "Open: ₹%{customdata[0]:,.2f} | High: ₹%{customdata[1]:,.2f}<br>"
                    "Low: ₹%{customdata[2]:,.2f} | Vol: %{customdata[3]:,.0f}<extra></extra>"
                ),
                name=f"{ticker} Close",
            ),
            row=1,
            col=1,
        )

      ma_styles = {
          "20 SMA": ("MA20", "#38bdf8"),
          "50 SMA": ("MA50", "#a78bfa"),
          "200 SMA": ("MA200", "#f59e0b"),
      }
      for ma_lbl in ma_overlays:
        col_key, col_hex = ma_styles[ma_lbl]
        main_fig.add_trace(
            go.Scatter(
                x=df_view.index,
                y=df_view[col_key],
                mode="lines",
                line=dict(color=col_hex, width=1.4),
                name=ma_lbl,
            ),
            row=1,
            col=1,
        )

      vol_colors = [
          "rgba(16, 185, 129, 0.55)" if c >= o else "rgba(244, 63, 94, 0.55)"
          for c, o in zip(df_view["Close"], df_view["Open"])
      ]
      main_fig.add_trace(
          go.Bar(
              x=df_view.index,
              y=df_view["Volume"],
              marker_color=vol_colors,
              name="Volume",
              showlegend=False,
          ),
          row=2,
          col=1,
      )

      main_fig.update_layout(
          height=470,
          paper_bgcolor="rgba(0,0,0,0)",
          plot_bgcolor="rgba(11, 17, 32, 0.65)",
          font=dict(family="Inter, sans-serif", color="#e2e8f0", size=12),
          margin=dict(l=12, r=12, t=28, b=12),
          xaxis_rangeslider_visible=False,
          hovermode="x unified",
          legend=dict(
              orientation="h",
              yanchor="bottom",
              y=1.01,
              xanchor="left",
              x=0,
              bgcolor="rgba(0,0,0,0)",
          ),
      )
      main_fig.update_yaxes(
          title_text="Price (₹)",
          gridcolor="rgba(148, 163, 184, 0.10)",
          row=1,
          col=1,
      )
      main_fig.update_yaxes(
          title_text="Volume",
          gridcolor="rgba(148, 163, 184, 0.08)",
          row=2,
          col=1,
      )
      main_fig.update_xaxes(gridcolor="rgba(148, 163, 184, 0.08)")
      st.plotly_chart(main_fig, use_container_width=True)

    with perf_col:
      d_close = ohlcv_max["Close"]

      def _calc_ret(n_bars: int) -> str:
        if len(d_close) > n_bars:
          r = (
              (spot / max(float(d_close.iloc[-1 - n_bars]), 1e-6)) - 1.0
          ) * 100.0
          c_hex = "#10b981" if r >= 0 else "#f43f5e"
          return f"<span style='color:{c_hex}; font-weight:700;'>{r:+.2f}%</span>"
        return "<span style='color:#64748b;'>Unavailable</span>"

      ytd_mask = d_close[d_close.index.year == end_dt.year]
      if not ytd_mask.empty:
        ytd_r = ((spot / max(float(ytd_mask.iloc[0]), 1e-6)) - 1.0) * 100.0
        ytd_hex = "#10b981" if ytd_r >= 0 else "#f43f5e"
        ytd_str = (
            f"<span style='color:{ytd_hex}; font-weight:700;'>{ytd_r:+.2f}%</span>"
        )
      else:
        ytd_str = "<span style='color:#64748b;'>Unavailable</span>"

      win_high = float(df_view["High"].max())
      win_low = float(df_view["Low"].min())
      avg_vol_win = float(df_view["Volume"].mean())
      win_ret = (
          (
              float(df_view["Close"].iloc[-1])
              / max(float(df_view["Close"].iloc[0]), 1e-6)
          )
          - 1.0
      ) * 100.0
      win_hex = "#10b981" if win_ret >= 0 else "#f43f5e"

      st.markdown(
          f"""
          <div class="crw-perf-box">
            <div style="font-family:'Space Grotesk',sans-serif; font-weight:700; font-size:0.98rem; color:#f8fafc; margin-bottom:8px;">
              Performance Summary
            </div>
            <div class="crw-perf-row">
              <span style="color:#94a3b8;">Selected ({tf_choice}) Return</span>
              <span style="color:{win_hex}; font-weight:700;">{win_ret:+.2f}%</span>
            </div>
            <div class="crw-perf-row">
              <span style="color:#94a3b8;">1 Month Return</span>
              {_calc_ret(21)}
            </div>
            <div class="crw-perf-row">
              <span style="color:#94a3b8;">3 Month Return</span>
              {_calc_ret(63)}
            </div>
            <div class="crw-perf-row">
              <span style="color:#94a3b8;">6 Month Return</span>
              {_calc_ret(126)}
            </div>
            <div class="crw-perf-row">
              <span style="color:#94a3b8;">Year-to-Date (YTD)</span>
              {ytd_str}
            </div>
            <div class="crw-perf-row">
              <span style="color:#94a3b8;">1 Year Return</span>
              {_calc_ret(252)}
            </div>
            <div class="crw-perf-row">
              <span style="color:#94a3b8;">3 Year Return</span>
              {_calc_ret(756)}
            </div>
            <div style="margin-top:10px; padding-top:8px; border-top:1px dashed rgba(148,163,184,0.2);">
              <div class="crw-perf-row">
                <span style="color:#94a3b8;">{tf_choice} Period High</span>
                <span style="color:#f8fafc; font-weight:600;">₹{win_high:,.2f}</span>
              </div>
              <div class="crw-perf-row">
                <span style="color:#94a3b8;">{tf_choice} Period Low</span>
                <span style="color:#f8fafc; font-weight:600;">₹{win_low:,.2f}</span>
              </div>
              <div class="crw-perf-row">
                <span style="color:#94a3b8;">Avg {bar_interval} Vol</span>
                <span style="color:#cbd5e1; font-weight:600;">{avg_vol_win:,.0f}</span>
              </div>
            </div>
          </div>
          """,
          unsafe_allow_html=True,
      )

  # --- SECTION C: FINANCIAL STATEMENT ANALYSIS (A, B, C + ANNUAL/QUARTERLY) ---
  st.markdown('<div id="sec-financials"></div>', unsafe_allow_html=True)
  st.markdown(
      """
      <div class="crw-sec-heading">Financial Statement Analysis</div>
      <div class="crw-sec-sub">Audited Income Statement, Balance Sheet &amp; Cash Flow Statement in ₹ Crores with period-over-period growth</div>
      """,
      unsafe_allow_html=True,
  )

  fin_ctrl1, fin_ctrl2 = st.columns([1.4, 2.6])
  with fin_ctrl1:
    fin_period = st.radio(
        "Reporting Period",
        ["Annual", "Quarterly"],
        horizontal=True,
        key="dd_fin_period_radio",
    )
  with fin_ctrl2:
    expand_all_rows = st.checkbox(
        "Show Full Statement Line Items (Expand Categories)",
        value=False,
        key="dd_fin_expand_chk",
    )

  max_stmt_rows = 45 if expand_all_rows else 15
  active_inc = inc_ann if fin_period == "Annual" else inc_qtr
  active_bs = bs_ann if fin_period == "Annual" else bs_qtr
  active_cf = cf_ann if fin_period == "Annual" else cf_qtr

  tab_inc, tab_bs, tab_cf = st.tabs([
      "A. Income Statement (P&L)",
      "B. Balance Sheet",
      "C. Cash Flow Statement",
  ])

  def _style_growth_col(val):
    if pd.isna(val):
      return "color: #64748b;"
    return (
        "color: #10b981; font-weight: 600;"
        if val >= 0
        else "color: #f43f5e; font-weight: 600;"
    )

  with tab_inc:
    inc_tbl = _build_formatted_statement_table(
        active_inc, max_rows=max_stmt_rows
    )
    if inc_tbl.empty:
      st.info(f"{fin_period} Income Statement data is unavailable for {ticker}.")
    else:
      styler = inc_tbl.style.format("{:,.2f}", na_rep="—")
      if "YoY / QoQ (%)" in inc_tbl.columns:
        styler = styler.map(_style_growth_col, subset=["YoY / QoQ (%)"])
      st.dataframe(styler, use_container_width=True, height=410)

  with tab_bs:
    bs_tbl = _build_formatted_statement_table(active_bs, max_rows=max_stmt_rows)
    if bs_tbl.empty:
      st.info(f"{fin_period} Balance Sheet data is unavailable for {ticker}.")
    else:
      styler = bs_tbl.style.format("{:,.2f}", na_rep="—")
      if "YoY / QoQ (%)" in bs_tbl.columns:
        styler = styler.map(_style_growth_col, subset=["YoY / QoQ (%)"])
      st.dataframe(styler, use_container_width=True, height=410)

  with tab_cf:
    cf_tbl = _build_formatted_statement_table(active_cf, max_rows=max_stmt_rows)
    if cf_tbl.empty:
      st.info(
          f"{fin_period} Cash Flow Statement data is unavailable for {ticker}."
      )
    else:
      styler = cf_tbl.style.format("{:,.2f}", na_rep="—")
      if "YoY / QoQ (%)" in cf_tbl.columns:
        styler = styler.map(_style_growth_col, subset=["YoY / QoQ (%)"])
      st.dataframe(styler, use_container_width=True, height=410)

  # --- SECTION D: VALUATION ANALYSIS DASHBOARD ---
  st.markdown('<div id="sec-valuation"></div>', unsafe_allow_html=True)
  st.markdown(
      """
      <div class="crw-sec-heading">Valuation Analysis &amp; Peer Multiples</div>
      <div class="crw-sec-sub">Clearly distinguishing reported exchange multiples, calculated metrics, and model-derived intrinsic estimates</div>
      """,
      unsafe_allow_html=True,
  )

  bvps = info.get("bookValue")
  graham_val = None
  if (
      eps_trailing is not None
      and bvps is not None
      and float(eps_trailing) > 0
      and float(bvps) > 0
  ):
    graham_val = float(np.sqrt(22.5 * float(eps_trailing) * float(bvps)))

  val_rows = [
      {
          "Valuation Metric": "Trailing P/E Ratio",
          "Value": _fmt_num(pe_trailing, "x"),
          "Classification": "Reported",
          "Methodology / Notes": "Current Spot Price divided by Trailing 12M Diluted EPS",
      },
      {
          "Valuation Metric": "Forward P/E Ratio",
          "Value": _fmt_num(pe_forward, "x"),
          "Classification": "Model Estimate",
          "Methodology / Notes": "Spot Price divided by consensus forward 12M EPS estimate",
      },
      {
          "Valuation Metric": "Price-to-Book (P/B)",
          "Value": _fmt_num(pb_ratio, "x"),
          "Classification": "Reported",
          "Methodology / Notes": "Market Capitalization divided by latest reported Book Value of Equity",
      },
      {
          "Valuation Metric": "EV / EBITDA",
          "Value": _fmt_num(ev_ebitda, "x"),
          "Classification": "Calculated",
          "Methodology / Notes": "Enterprise Value divided by trailing 12M EBITDA",
      },
      {
          "Valuation Metric": "Price-to-Sales (P/S)",
          "Value": _fmt_num(price_to_sales, "x"),
          "Classification": "Calculated",
          "Methodology / Notes": "Market Capitalization divided by trailing 12M Total Revenue",
      },
      {
          "Valuation Metric": "PEG Ratio",
          "Value": _fmt_num(peg_ratio, "x"),
          "Classification": "Model Estimate",
          "Methodology / Notes": "P/E ratio divided by expected annual EPS growth rate",
      },
      {
          "Valuation Metric": "Enterprise Value",
          "Value": _fmt_inr_cr(ent_val),
          "Classification": "Calculated",
          "Methodology / Notes": "Market Cap + Total Debt + Minority Interest − Cash & Equivalents",
      },
      {
          "Valuation Metric": "Graham Intrinsic Reference",
          "Value": _fmt_num(graham_val, "", "₹"),
          "Classification": "Model Estimate",
          "Methodology / Notes": "√(22.5 × Trailing EPS × Book Value/Share); valid only when EPS > 0 & BVPS > 0",
      },
  ]

  v_left, v_right = st.columns([1.45, 1.15])
  with v_left:
    st.dataframe(
        pd.DataFrame(val_rows), hide_index=True, use_container_width=True
    )

  with v_right:
    val_chart_fig = go.Figure()
    if (
        not ohlcv_max.empty
        and eps_trailing is not None
        and float(eps_trailing) > 0
    ):
      pe_hist_s = ohlcv_max["Close"].tail(504) / float(eps_trailing)
      med_pe_2y = float(pe_hist_s.median())
      val_chart_fig.add_trace(
          go.Scatter(
              x=pe_hist_s.index,
              y=pe_hist_s.values,
              mode="lines",
              line=dict(color="#a78bfa", width=2.2),
              name="Implied P/E (Price / TTM EPS)",
          )
      )
      val_chart_fig.add_hline(
          y=med_pe_2y,
          line_dash="dash",
          line_color="#2dd4bf",
          annotation_text=f"2Y Median: {med_pe_2y:.1f}x",
      )
      val_chart_fig.update_layout(
          title="2-Year Implied P/E Multiple Trajectory",
          height=315,
          paper_bgcolor="rgba(0,0,0,0)",
          plot_bgcolor="rgba(11, 17, 32, 0.65)",
          font=dict(family="Inter, sans-serif", color="#e2e8f0", size=11),
          margin=dict(l=10, r=10, t=38, b=10),
          yaxis_title="P/E Multiple (x)",
      )
      val_chart_fig.update_xaxes(gridcolor="rgba(148,163,184,0.08)")
      val_chart_fig.update_yaxes(gridcolor="rgba(148,163,184,0.10)")
      st.plotly_chart(val_chart_fig, use_container_width=True)
    else:
      st.info(
          "Historical P/E band requires positive trailing EPS and historical price series."
      )

  same_sec_peers = [
      s
      for s, b in DEFAULT_SECTOR_MAP.items()
      if b == sector_bench and s != ticker
  ][:3]
  if same_sec_peers:
    with st.expander(
        f"Sector Peer Valuation Benchmark ({sector_bench} Peers)", expanded=False
    ):
      peer_rows = []
      for p_sym in [ticker] + same_sec_peers:
        p_info = (
            info
            if p_sym == ticker
            else fetch_stock_deep_fundamentals(p_sym)["info"]
        )
        peer_rows.append({
            "Ticker": p_sym,
            "Company": COMPANY_DIRECTORY.get(p_sym, p_sym),
            "Market Cap": _fmt_inr_cr(p_info.get("marketCap")),
            "Trailing P/E": _fmt_num(p_info.get("trailingPE"), "x"),
            "Forward P/E": _fmt_num(p_info.get("forwardPE"), "x"),
            "P/B Ratio": _fmt_num(p_info.get("priceToBook"), "x"),
            "EV/EBITDA": _fmt_num(p_info.get("enterpriseToEbitda"), "x"),
            "ROE": _fmt_pct_ratio(p_info.get("returnOnEquity")),
        })
      st.dataframe(
          pd.DataFrame(peer_rows), hide_index=True, use_container_width=True
      )

  # --- SECTION E: PROFITABILITY & FINANCIAL HEALTH ---
  st.markdown('<div id="sec-profitability"></div>', unsafe_allow_html=True)
  st.markdown(
      """
      <div class="crw-sec-heading">Profitability, Margins &amp; Balance Sheet Health</div>
      <div class="crw-sec-sub">Multi-year revenue, EBITDA &amp; net profit progression alongside margin structure, leverage, and free cash flow</div>
      """,
      unsafe_allow_html=True,
  )

  rev_s = _extract_statement_rows(inc_ann, ["Total Revenue", "Operating Revenue"])
  ebitda_s = _extract_statement_rows(inc_ann, ["EBITDA", "Normalized EBITDA"])
  ni_s = _extract_statement_rows(
      inc_ann, ["Net Income", "Net Income Common Stockholders"]
  )
  gp_s = _extract_statement_rows(inc_ann, ["Gross Profit"])
  op_inc_s = _extract_statement_rows(inc_ann, ["Operating Income", "EBIT"])
  fcf_s = _extract_statement_rows(cf_ann, ["Free Cash Flow"])

  def _latest_yoy(s: pd.Series | None) -> float | None:
    if s is not None and len(s) >= 2 and abs(float(s.iloc[-2])) > 1e-6:
      return (
          (float(s.iloc[-1]) - float(s.iloc[-2])) / abs(float(s.iloc[-2]))
      ) * 100.0
    return None

  rev_g = _latest_yoy(rev_s) or (
      float(info["revenueGrowth"]) * 100.0
      if info.get("revenueGrowth") is not None
      else None
  )
  ebitda_g = _latest_yoy(ebitda_s)
  ni_g = _latest_yoy(ni_s) or (
      float(info["earningsGrowth"]) * 100.0
      if info.get("earningsGrowth") is not None
      else None
  )

  gross_m = (
      float(info["grossMargins"]) * 100.0
      if info.get("grossMargins") is not None
      else None
  )
  op_m = (
      float(info["operatingMargins"]) * 100.0
      if info.get("operatingMargins") is not None
      else None
  )
  net_m = (
      float(info["profitMargins"]) * 100.0
      if info.get("profitMargins") is not None
      else None
  )

  dte_raw = info.get("debtToEquity")
  dte_ratio = float(dte_raw) / 100.0 if dte_raw is not None else None
  curr_ratio = info.get("currentRatio")
  int_exp_latest = _get_latest_val(
      inc_ann, ["Interest Expense", "Interest Expense Non Operating"]
  )
  int_cov = None
  if (
      ebit_latest is not None
      and int_exp_latest is not None
      and abs(int_exp_latest) > 1e-6
  ):
    int_cov = ebit_latest / abs(int_exp_latest)
  fcf_latest = (
      float(fcf_s.iloc[-1])
      if (fcf_s is not None and not fcf_s.empty)
      else info.get("freeCashflow")
  )

  p_chart1, p_chart2 = st.columns(2)
  with p_chart1:
    if rev_s is not None and not rev_s.empty:
      yrs = [str(x)[:4] for x in rev_s.index]
      fig_growth = go.Figure()
      fig_growth.add_trace(
          go.Bar(
              x=yrs,
              y=rev_s.values / 1e7,
              name="Revenue (₹ Cr)",
              marker_color="#38bdf8",
          )
      )
      if ebitda_s is not None and not ebitda_s.empty:
        fig_growth.add_trace(
            go.Bar(
                x=[str(x)[:4] for x in ebitda_s.index],
                y=ebitda_s.values / 1e7,
                name="EBITDA (₹ Cr)",
                marker_color="#a78bfa",
            )
        )
      if ni_s is not None and not ni_s.empty:
        fig_growth.add_trace(
            go.Bar(
                x=[str(x)[:4] for x in ni_s.index],
                y=ni_s.values / 1e7,
                name="Net Profit (₹ Cr)",
                marker_color="#10b981",
            )
        )
      fig_growth.update_layout(
          title="Annual Revenue, EBITDA & Net Profit (₹ Crores)",
          barmode="group",
          height=320,
          paper_bgcolor="rgba(0,0,0,0)",
          plot_bgcolor="rgba(11, 17, 32, 0.65)",
          font=dict(family="Inter, sans-serif", color="#e2e8f0", size=11),
          margin=dict(l=10, r=10, t=38, b=10),
          legend=dict(orientation="h", y=1.02, x=0),
      )
      fig_growth.update_yaxes(gridcolor="rgba(148,163,184,0.10)")
      st.plotly_chart(fig_growth, use_container_width=True)
    else:
      st.info(
          f"Multi-year Revenue/EBITDA breakdown is unavailable for {ticker}."
      )

  with p_chart2:
    if (
        rev_s is not None
        and not rev_s.empty
        and (gp_s is not None or op_inc_s is not None or ni_s is not None)
    ):
      yrs_m = [str(x)[:4] for x in rev_s.index]
      fig_margin = go.Figure()
      if gp_s is not None:
        aligned_gp = (gp_s.reindex(rev_s.index) / rev_s) * 100.0
        fig_margin.add_trace(
            go.Scatter(
                x=yrs_m,
                y=aligned_gp.values,
                mode="lines+markers",
                line=dict(color="#2dd4bf", width=2.2),
                name="Gross Margin (%)",
            )
        )
      if op_inc_s is not None:
        aligned_op = (op_inc_s.reindex(rev_s.index) / rev_s) * 100.0
        fig_margin.add_trace(
            go.Scatter(
                x=yrs_m,
                y=aligned_op.values,
                mode="lines+markers",
                line=dict(color="#a78bfa", width=2.2),
                name="Operating Margin (%)",
            )
        )
      if ni_s is not None:
        aligned_ni = (ni_s.reindex(rev_s.index) / rev_s) * 100.0
        fig_margin.add_trace(
            go.Scatter(
                x=yrs_m,
                y=aligned_ni.values,
                mode="lines+markers",
                line=dict(color="#10b981", width=2.2),
                name="Net Profit Margin (%)",
            )
        )
      fig_margin.update_layout(
          title="Profitability Margin Trends (%)",
          height=320,
          paper_bgcolor="rgba(0,0,0,0)",
          plot_bgcolor="rgba(11, 17, 32, 0.65)",
          font=dict(family="Inter, sans-serif", color="#e2e8f0", size=11),
          margin=dict(l=10, r=10, t=38, b=10),
          yaxis_title="Margin (%)",
          legend=dict(orientation="h", y=1.02, x=0),
      )
      fig_margin.update_yaxes(gridcolor="rgba(148,163,184,0.10)")
      st.plotly_chart(fig_margin, use_container_width=True)
    else:
      st.info(
          f"Historical margin ratio trends are unavailable for {ticker}."
      )

  p_chart3, p_table_col = st.columns([1.15, 1.35])
  with p_chart3:
    if fcf_s is not None and not fcf_s.empty:
      fcf_yrs = [str(x)[:4] for x in fcf_s.index]
      fcf_vals = fcf_s.values / 1e7
      fcf_cols = ["#10b981" if v >= 0 else "#f43f5e" for v in fcf_vals]
      fig_fcf = go.Figure(
          go.Bar(
              x=fcf_yrs,
              y=fcf_vals,
              marker_color=fcf_cols,
              name="Free Cash Flow (₹ Cr)",
          )
      )
      fig_fcf.update_layout(
          title="Annual Free Cash Flow Generation (₹ Crores)",
          height=295,
          paper_bgcolor="rgba(0,0,0,0)",
          plot_bgcolor="rgba(11, 17, 32, 0.65)",
          font=dict(family="Inter, sans-serif", color="#e2e8f0", size=11),
          margin=dict(l=10, r=10, t=38, b=10),
          yaxis_title="₹ Crores",
      )
      fig_fcf.update_yaxes(gridcolor="rgba(148,163,184,0.10)")
      st.plotly_chart(fig_fcf, use_container_width=True)
    else:
      st.info(f"Historical Free Cash Flow series is unavailable for {ticker}.")

  with p_table_col:
    health_df = pd.DataFrame({
        "Indicator": [
            "Revenue Growth (YoY)",
            "EBITDA Growth (YoY)",
            "Net Profit Growth (YoY)",
            "Gross Profit Margin",
            "Operating Margin",
            "Net Profit Margin",
            "Return on Equity (ROE)",
            "Return on Capital Employed (ROCE)",
            "Debt-to-Equity Ratio",
            "Interest Coverage (EBIT / Int.)",
            "Current Ratio",
            "Latest Free Cash Flow",
        ],
        "Value": [
            _fmt_pct_ratio(rev_g, already_pct=True),
            _fmt_pct_ratio(ebitda_g, already_pct=True),
            _fmt_pct_ratio(ni_g, already_pct=True),
            _fmt_pct_ratio(gross_m, already_pct=True),
            _fmt_pct_ratio(op_m, already_pct=True),
            _fmt_pct_ratio(net_m, already_pct=True),
            _fmt_pct_ratio(roe_val, already_pct=False),
            _fmt_pct_ratio(roce_val, already_pct=False),
            _fmt_num(dte_ratio, "x"),
            _fmt_num(int_cov, "x"),
            _fmt_num(curr_ratio, "x"),
            _fmt_inr_cr(fcf_latest),
        ],
    })
    st.dataframe(
        health_df, hide_index=True, use_container_width=True, height=295
    )

  # --- SECTION F: DIVIDEND ANALYSIS ---
  st.markdown('<div id="sec-dividends"></div>', unsafe_allow_html=True)
  st.markdown(
      """
      <div class="crw-sec-heading">Dividend History &amp; Shareholder Payout Analysis</div>
      <div class="crw-sec-sub">Historical cash distributions, dividend yield, payout sustainability, and annual dividend growth</div>
      """,
      unsafe_allow_html=True,
  )

  payout_ratio = info.get("payoutRatio")
  if div_s.empty:
    st.info(
        f"No historical cash dividend records were returned for {ticker}."
    )
  else:
    ann_divs = div_s.groupby(div_s.index.year).sum()
    div_cagr = None
    if len(ann_divs) >= 2 and float(ann_divs.iloc[0]) > 0:
      n_yrs = max(int(ann_divs.index[-1] - ann_divs.index[0]), 1)
      div_cagr = (
          (float(ann_divs.iloc[-1]) / float(ann_divs.iloc[0])) ** (1.0 / n_yrs)
          - 1.0
      ) * 100.0
    consistency_yrs = int((ann_divs > 0).sum())

    d_left, d_right = st.columns([1.8, 1.0])
    with d_left:
      fig_div = go.Figure(
          go.Bar(
              x=[str(y) for y in ann_divs.index],
              y=ann_divs.values,
              marker_color="#2dd4bf",
              name="Annual Dividend / Share (₹)",
          )
      )
      fig_div.update_layout(
          title="Annual Cash Dividends Paid per Share (₹)",
          height=280,
          paper_bgcolor="rgba(0,0,0,0)",
          plot_bgcolor="rgba(11, 17, 32, 0.65)",
          font=dict(family="Inter, sans-serif", color="#e2e8f0", size=11),
          margin=dict(l=10, r=10, t=38, b=10),
          yaxis_title="₹ / Share",
      )
      fig_div.update_yaxes(gridcolor="rgba(148,163,184,0.10)")
      st.plotly_chart(fig_div, use_container_width=True)

    with d_right:
      div_summary_df = pd.DataFrame({
          "Dividend Metric": [
              "Trailing Dividend Yield",
              "Dividend Payout Ratio",
              "Latest Annual Dividend / Sh",
              "Annual Dividend CAGR",
              "Payout Consistency",
          ],
          "Value": [
              _fmt_pct_ratio(div_yield, already_pct=False),
              _fmt_pct_ratio(payout_ratio, already_pct=False),
              f"₹{float(ann_divs.iloc[-1]):,.2f}",
              _fmt_pct_ratio(div_cagr, already_pct=True),
              f"{consistency_yrs} of {len(ann_divs)} Years Paid",
          ],
      })
      st.dataframe(
          div_summary_df, hide_index=True, use_container_width=True, height=280
      )

  # --- SECTION G: INTERACTIVE TECHNICAL ANALYSIS WORKSPACE ---
  st.markdown('<div id="sec-technicals"></div>', unsafe_allow_html=True)
  st.markdown(
      """
      <div class="crw-sec-heading">Interactive Technical Analysis Workspace</div>
      <div class="crw-sec-sub">Toggleable 20/50/100/200-day SMAs, Bollinger Bands, 14D RSI, MACD (12, 26, 9), Realized Volatility &amp; Beta</div>
      """,
      unsafe_allow_html=True,
  )

  if ohlcv_max.empty or len(ohlcv_max) < 30:
    st.info(
        f"Insufficient historical price bars to compute technical oscillators for {ticker}."
    )
  else:
    t_ctrl1, t_ctrl2 = st.columns([2.2, 1.0])
    with t_ctrl1:
      active_overlays = st.multiselect(
          "Toggle Price Overlays",
          ["20 SMA", "50 SMA", "100 SMA", "200 SMA", "Bollinger Bands (20, 2)"],
          default=["20 SMA", "50 SMA", "200 SMA", "Bollinger Bands (20, 2)"],
          key="dd_tech_overlays_ms",
      )
    with t_ctrl2:
      osc_panel_choice = st.radio(
          "Lower Oscillator",
          ["RSI (14)", "MACD (12, 26, 9)"],
          horizontal=True,
          key="dd_tech_osc_radio",
      )

    t_df = ohlcv_max.tail(365).copy()
    close_s = t_df["Close"]
    t_df["SMA20"] = close_s.rolling(20).mean()
    t_df["SMA50"] = close_s.rolling(50).mean()
    t_df["SMA100"] = close_s.rolling(100).mean()
    t_df["SMA200"] = close_s.rolling(200).mean()
    bb_std = close_s.rolling(20).std()
    t_df["BB_UPPER"] = t_df["SMA20"] + 2.0 * bb_std
    t_df["BB_LOWER"] = t_df["SMA20"] - 2.0 * bb_std

    delta_t = close_s.diff()
    gain_t = delta_t.clip(lower=0).rolling(14).mean()
    loss_t = (-delta_t.clip(upper=0)).rolling(14).mean()
    rs_t = gain_t / loss_t.replace(0, np.nan)
    t_df["RSI14"] = 100.0 - (100.0 / (1.0 + rs_t))

    ema12 = close_s.ewm(span=12, adjust=False).mean()
    ema26 = close_s.ewm(span=26, adjust=False).mean()
    t_df["MACD"] = ema12 - ema26
    t_df["MACD_SIG"] = t_df["MACD"].ewm(span=9, adjust=False).mean()
    t_df["MACD_HIST"] = t_df["MACD"] - t_df["MACD_SIG"]

    log_ret_1y = np.log(ohlcv_max["Close"] / ohlcv_max["Close"].shift(1)).tail(
        252
    )
    hist_vol_ann = float(log_ret_1y.std() * np.sqrt(252)) * 100.0
    beta_val = info.get("beta") or cal.get("sector_beta")

    tech_fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.05,
        row_heights=[0.70, 0.30],
    )
    tech_fig.add_trace(
        go.Scatter(
            x=t_df.index,
            y=t_df["Close"],
            mode="lines",
            line=dict(color="#f8fafc", width=2.0),
            name="Close",
        ),
        row=1,
        col=1,
    )

    if "Bollinger Bands (20, 2)" in active_overlays:
      tech_fig.add_trace(
          go.Scatter(
              x=t_df.index,
              y=t_df["BB_UPPER"],
              mode="lines",
              line=dict(color="rgba(56, 189, 248, 0.45)", width=1, dash="dot"),
              name="BB Upper",
          ),
          row=1,
          col=1,
      )
      tech_fig.add_trace(
          go.Scatter(
              x=t_df.index,
              y=t_df["BB_LOWER"],
              mode="lines",
              line=dict(color="rgba(56, 189, 248, 0.45)", width=1, dash="dot"),
              fill="tonexty",
              fillcolor="rgba(56, 189, 248, 0.06)",
              name="BB Lower",
          ),
          row=1,
          col=1,
      )

    sma_map = {
        "20 SMA": ("SMA20", "#2dd4bf"),
        "50 SMA": ("SMA50", "#a78bfa"),
        "100 SMA": ("SMA100", "#38bdf8"),
        "200 SMA": ("SMA200", "#f59e0b"),
    }
    for s_lbl, (col_n, col_c) in sma_map.items():
      if s_lbl in active_overlays:
        tech_fig.add_trace(
            go.Scatter(
                x=t_df.index,
                y=t_df[col_n],
                mode="lines",
                line=dict(color=col_c, width=1.4),
                name=s_lbl,
            ),
            row=1,
            col=1,
        )

    if osc_panel_choice == "RSI (14)":
      tech_fig.add_trace(
          go.Scatter(
              x=t_df.index,
              y=t_df["RSI14"],
              mode="lines",
              line=dict(color="#a78bfa", width=1.8),
              name="RSI (14)",
          ),
          row=2,
          col=1,
      )
      tech_fig.add_hline(
          y=70, line_dash="dash", line_color="#f43f5e", row=2, col=1
      )
      tech_fig.add_hline(
          y=30, line_dash="dash", line_color="#10b981", row=2, col=1
      )
      tech_fig.update_yaxes(title_text="RSI", range=[0, 100], row=2, col=1)
    else:
      hist_colors = [
          "#10b981" if v >= 0 else "#f43f5e"
          for v in t_df["MACD_HIST"].fillna(0)
      ]
      tech_fig.add_trace(
          go.Bar(
              x=t_df.index,
              y=t_df["MACD_HIST"],
              marker_color=hist_colors,
              name="MACD Hist",
          ),
          row=2,
          col=1,
      )
      tech_fig.add_trace(
          go.Scatter(
              x=t_df.index,
              y=t_df["MACD"],
              mode="lines",
              line=dict(color="#2dd4bf", width=1.5),
              name="MACD",
          ),
          row=2,
          col=1,
      )
      tech_fig.add_trace(
          go.Scatter(
              x=t_df.index,
              y=t_df["MACD_SIG"],
              mode="lines",
              line=dict(color="#f59e0b", width=1.3),
              name="Signal",
          ),
          row=2,
          col=1,
      )
      tech_fig.update_yaxes(title_text="MACD", row=2, col=1)

    tech_fig.update_layout(
        height=440,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(11, 17, 32, 0.65)",
        font=dict(family="Inter, sans-serif", color="#e2e8f0", size=11),
        margin=dict(l=12, r=12, t=24, b=12),
        hovermode="x unified",
        legend=dict(orientation="h", y=1.02, x=0),
    )
    tech_fig.update_yaxes(
        title_text="Price (₹)", gridcolor="rgba(148,163,184,0.10)", row=1, col=1
    )
    tech_fig.update_xaxes(gridcolor="rgba(148,163,184,0.08)")
    st.plotly_chart(tech_fig, use_container_width=True)

    latest_rsi = float(t_df["RSI14"].iloc[-1]) if pd.notna(t_df["RSI14"].iloc[-1]) else np.nan
    latest_macd = float(t_df["MACD"].iloc[-1]) if pd.notna(t_df["MACD"].iloc[-1]) else np.nan
    ts_c1, ts_c2, ts_c3, ts_c4 = st.columns(4)
    ts_c1.metric("14-Day RSI", _fmt_num(latest_rsi))
    ts_c2.metric("MACD (12,26,9)", _fmt_num(latest_macd))
    ts_c3.metric("1Y Historical Volatility", f"{hist_vol_ann:.2f}%")
    ts_c4.metric("Beta (Market / Sector)", _fmt_num(beta_val))

  # --- SECTION H: RISK & REGIME INTELLIGENCE SNAPSHOT ---
  st.markdown('<div id="sec-risk"></div>', unsafe_allow_html=True)
  st.markdown(
      """
      <div class="crw-sec-heading">Risk Profile &amp; Market Regime Snapshot</div>
      <div class="crw-sec-sub">Maximum drawdown, tail-risk VaR (95%), benchmark correlation, and calibrated stress-regime probability</div>
      """,
      unsafe_allow_html=True,
  )

  if not clean_panel.empty:
    ret_1y_s = clean_panel["stock_ret"].tail(252)
    sec_ret_1y_s = clean_panel["sec_ret"].tail(252)
    cum_px = clean_panel["stock"].tail(252)
    rolling_peak = cum_px.cummax()
    max_dd_pct = float(((cum_px / rolling_peak) - 1.0).min()) * 100.0
    var_95_daily = float(np.percentile(ret_1y_s, 5)) * 100.0
    corr_bench = float(ret_1y_s.corr(sec_ret_1y_s))
    stress_p = float(cal.get("latest_smoothed_stress_prob", 0.20)) * 100.0

    rk1, rk2, rk3, rk4 = st.columns(4)
    rk1.metric("1Y Maximum Drawdown", f"{max_dd_pct:.2f}%")
    rk2.metric("Daily 95% Value-at-Risk", f"{var_95_daily:.2f}%")
    rk3.metric(f"Correlation vs {sector_bench}", f"{corr_bench:.2f}")
    rk4.metric(
        "Regime Stress Probability",
        f"{stress_p:.1f}%",
        help="Smoothed Markov-switching stress regime state probability.",
    )

  # --- SECTION I: NEWS & CORPORATE EVENTS ---
  st.markdown('<div id="sec-news"></div>', unsafe_allow_html=True)
  st.markdown(
      """
      <div class="crw-sec-heading">News, Earnings Announcements &amp; Corporate Events</div>
      <div class="crw-sec-sub">Live financial news feed with VADER sentiment scoring and upcoming corporate calendar events</div>
      """,
      unsafe_allow_html=True,
  )

  avg_sent, news_list = fetch_live_news_signals(ticker)
  n_col, ev_col = st.columns([1.85, 1.15])

  with n_col:
    if not news_list:
      st.info(f"No live news articles were returned for {ticker}.")
    else:
      for art in news_list[:8]:
        sc = art["score"]
        badge_col = (
            "#10b981"
            if sc > 0.1
            else ("#f43f5e" if sc < -0.1 else "#94a3b8")
        )
        tone_lbl = (
            "BULLISH"
            if sc > 0.1
            else ("BEARISH" if sc < -0.1 else "NEUTRAL")
        )
        href = art["link"] if art["link"] else "#"
        st.markdown(
            f"""
            <div class="crw-event-card">
              <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:5px; font-size:0.75rem; color:#94a3b8;">
                <span><b>{art['source']}</b> &nbsp;•&nbsp; {art['published']}</span>
                <span style="color:{badge_col}; font-weight:700;">{tone_lbl} ({sc:+.2f})</span>
              </div>
              <a class="crw-news-anchor" href="{href}" target="_blank" rel="noopener noreferrer">{art['title']}</a>
            </div>
            """,
            unsafe_allow_html=True,
        )

  with ev_col:
    st.markdown("**Corporate Calendar & Upcoming Events**")
    if not cal_events_df.empty:
      st.dataframe(cal_events_df, hide_index=True, use_container_width=True)
    else:
      st.info(
          f"No upcoming earnings or corporate action dates reported in Yahoo Finance calendar for {ticker}."
      )

  st.markdown(
      """
      <div class="footer-bar">
        EQUITAS &nbsp;|&nbsp; EQUITY INTELLIGENCE PLATFORM &nbsp;|&nbsp; Understand. Analyse. Anticipate. &nbsp;•&nbsp; Created by Drishti Poddar.
      </div>
      """,
      unsafe_allow_html=True,
  )


# ==============================================================================
# REGIME INTELLIGENCE (PRESERVED ENGINE WITH EQUITAS BRANDING)
# ==============================================================================
def render_og_studio_page():
  st.markdown(
      """
      <div class="page-header">
        <div class="page-header-title">Regime Intelligence — Market Regime Engine</div>
        <div class="page-header-sub">
          Live Market Movement, 2025→2026 Prediction Audit, Macro/Commodity/News Tilts &amp; Monte Carlo Regime Simulation
        </div>
      </div>
      """,
      unsafe_allow_html=True,
  )

  ticker, sector_bench, cal = render_inline_stock_picker("og")
  clean = load_history_panel(ticker, sector_bench)
  spot = fetch_live_spot(ticker, float(clean["stock"].iloc[-1]))
  macro = fetch_live_macro_signals()
  avg_news_sent, headlines = fetch_live_news_signals(ticker)
  tech = compute_technical_state(clean, spot)

  normal_mu = float(cal.get("normal_mu_ann", 0.11))
  normal_vol = float(
      cal.get(
          "normal_vol_ann",
          max(float(clean["stock_ret"].std() * np.sqrt(252)) * 0.85, 0.12),
      )
  )
  stress_mu = float(cal.get("stress_mu_ann", -0.14))
  stress_vol = float(
      cal.get(
          "stress_vol_ann",
          max(float(clean["stock_ret"].std() * np.sqrt(252)) * 1.35, 0.22),
      )
  )
  p_stay_normal = float(cal.get("p_stay_normal", 0.95))
  p_stay_stress = float(cal.get("p_stay_stress", 0.85))
  base_stress_prob = float(cal.get("latest_smoothed_stress_prob", 0.20))
  sector_beta = float(cal.get("sector_beta", 1.0))
  news_sens = float(cal.get("news_drift_sensitivity", 0.10))
  fund_tilt = float(
      cal.get("fundamentals", {}).get("fundamental_drift_tilt", 0.0)
  )
  macro_betas = cal.get("macro_factor_betas", {})

  with st.expander(
      "Simulation & Live Signal Controls (Click to Adjust)", expanded=False
  ):
    c1, c2, c3, c4 = st.columns(4)
    with c1:
      st.session_state.w_news = st.slider(
          "News Sentiment Weight", 0.0, 2.0, float(st.session_state.w_news), 0.1
      )
      st.session_state.w_macro = st.slider(
          "Macro / Commodity Weight",
          0.0,
          2.0,
          float(st.session_state.w_macro),
          0.1,
      )
    with c2:
      st.session_state.w_tech = st.slider(
          "Technical Tilt Weight", 0.0, 2.0, float(st.session_state.w_tech), 0.1
      )
      st.session_state.w_shift = st.slider(
          "Manual Drift Shock (%)",
          -15.0,
          15.0,
          float(st.session_state.w_shift),
          0.5,
      )
    with c3:
      st.session_state.forecast_days = st.selectbox(
          "Forecast Horizon (Days)", [63, 126, 252, 504], index=2
      )
      st.session_state.n_paths = st.selectbox(
          "Monte Carlo Paths", [1000, 2000, 3500], index=1
      )
    with c4:
      auto_refresh = st.toggle("Live Auto-Refresh", value=False)
      st.session_state.refresh_sec = st.slider(
          "Refresh Cadence (sec)", 10, 60, int(st.session_state.refresh_sec), 5
      )

  macro_drift = 0.0
  for k, beta_m in macro_betas.items():
    if k in macro:
      macro_drift += float(beta_m) * float(macro[k]["chg_5d"]) * 12.0
  macro_drift = float(np.clip(macro_drift, -0.15, 0.15))

  total_drift_adj = float(
      np.clip(
          fund_tilt
          + st.session_state.w_news * news_sens * avg_news_sent
          + st.session_state.w_macro * macro_drift
          + st.session_state.w_tech * tech["tech_drift_adj"]
          + (st.session_state.w_shift / 100.0),
          -0.40,
          0.40,
      )
  )

  vix_lvl = macro["vix"]["level"]
  vix_boost = (
      max((vix_lvl - 15.0) * 0.02, 0.0) if not np.isnan(vix_lvl) else 0.0
  )
  stress_prob_init = float(
      np.clip(
          base_stress_prob + vix_boost + max(-avg_news_sent * 0.25, 0.0),
          0.08,
          0.92,
      )
  )

  horizon_days = int(st.session_state.forecast_days)
  n_paths = int(st.session_state.n_paths)
  paths = simulate_regime_switching_paths(
      s0=spot,
      sec_spot=float(clean["sector"].iloc[-1]),
      sec_mu=float(clean["sec_ret"].mean() * 252) * 0.5,
      sec_vol=float(clean["sec_ret"].std() * np.sqrt(252)),
      sector_beta=sector_beta,
      normal_mu=normal_mu + total_drift_adj,
      normal_vol=normal_vol,
      stress_mu=stress_mu + total_drift_adj * 0.75,
      stress_vol=stress_vol,
      stress_prob_init=stress_prob_init,
      p_stay_normal=p_stay_normal,
      p_stay_stress=p_stay_stress,
      n_steps=horizon_days,
      n_paths=n_paths,
      seed=42,
  )
  p10, p25, p50, p75, p90 = np.percentile(paths, [10, 25, 50, 75, 90], axis=0)
  med_end = float(p50[-1])
  upside_pct = ((med_end / max(spot, 1e-6)) - 1.0) * 100.0

  m1, m2, m3, m4, m5 = st.columns(5)
  m1.metric("Live Spot Price", f"₹{spot:,.2f}")
  m2.metric(
      f"{horizon_days}D Median Target",
      f"₹{med_end:,.2f}",
      f"{upside_pct:+.2f}%",
  )
  m3.metric("80% Confidence Band", f"₹{p10[-1]:,.0f} – ₹{p90[-1]:,.0f}")
  m4.metric("Stress Regime Prob", f"{stress_prob_init*100:.1f}%")
  m5.metric("Net Drift Tilt", f"{total_drift_adj*100:+.2f}%")

  st.markdown("### Market Trajectory & Historical Prediction Audit")
  mode_choice = st.radio(
      "Select View",
      [
          "Last Year vs. Present",
          "2025 Prediction vs. 2026 Reality",
          "Present vs. Next Year",
      ],
      horizontal=True,
      key="og_mode_radio",
  )

  fig = go.Figure()
  if mode_choice == "Last Year vs. Present":
    hist_1y = clean["stock"].tail(252).copy()
    hist_1y.iloc[-1] = spot
    fig.add_trace(
        go.Scatter(
            x=hist_1y.index,
            y=hist_1y.values,
            mode="lines",
            line=dict(color="#2dd4bf", width=2.4),
            name=f"{ticker} Actual (1Y)",
        )
    )
    fig.update_layout(title=f"{ticker} — Trailing 1-Year Realized Price Path")
  elif mode_choice == "2025 Prediction vs. 2026 Reality":
    audit = compute_past_2025_to_2026_audit(clean, cal, spot)
    actual_post = clean[clean.index >= "2025-11-01"]["stock"]
    fig.add_trace(
        go.Scatter(
            x=actual_post.index,
            y=actual_post.values,
            mode="lines",
            line=dict(color="#10b981", width=2.5),
            name="Actual Realized Path",
        )
    )
    if audit is not None:
      fig.add_trace(
          go.Scatter(
              x=audit["dates"],
              y=audit["p90"],
              mode="lines",
              line=dict(width=0),
              showlegend=False,
          )
      )
      fig.add_trace(
          go.Scatter(
              x=audit["dates"],
              y=audit["p10"],
              mode="lines",
              line=dict(width=0),
              fill="tonexty",
              fillcolor="rgba(167, 139, 250, 0.16)",
              name="Dec 2025 80% Cone",
          )
      )
      fig.add_trace(
          go.Scatter(
              x=audit["dates"],
              y=audit["p50"],
              mode="lines",
              line=dict(color="#a78bfa", width=2.2, dash="dash"),
              name="Dec 2025 Median Forecast",
          )
      )
      st.markdown(
          f"""
          <div class="insight-card {'pos' if audit['in_cone'] else 'warn'}">
            <b>Out-of-Sample Audit ({audit['as_of_date']} → Present):</b>
            Prior Median Target: <b>₹{audit['past_target_med']:,.2f}</b> vs. Current Spot: <b>₹{spot:,.2f}</b>
            (Deviation: <b>{audit['dev_pct']:+.2f}%</b> | Inside 80% Cone: <b>{'Yes' if audit['in_cone'] else 'No'}</b>)
          </div>
          """,
          unsafe_allow_html=True,
      )
    fig.update_layout(
        title=f"{ticker} — Dec 2025 Regime Forecast vs. Realized Trajectory"
    )
  else:
    hist_tail = clean["stock"].tail(126).copy()
    hist_tail.iloc[-1] = spot
    fwd_dates = pd.bdate_range(start=hist_tail.index[-1], periods=len(p50))
    fig.add_trace(
        go.Scatter(
            x=hist_tail.index,
            y=hist_tail.values,
            mode="lines",
            line=dict(color="#38bdf8", width=2.2),
            name="Recent 6M Actual",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=fwd_dates,
            y=p90,
            mode="lines",
            line=dict(width=0),
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=fwd_dates,
            y=p10,
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor="rgba(45, 212, 191, 0.15)",
            name="80% Forecast Cone",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=fwd_dates,
            y=p50,
            mode="lines",
            line=dict(color="#2dd4bf", width=2.5),
            name="Median Regime Forecast",
        )
    )
    fig.update_layout(
        title=f"{ticker} — {horizon_days}-Day Regime-Switching Monte Carlo Projection"
    )

  fig.update_layout(
      height=430,
      paper_bgcolor="rgba(0,0,0,0)",
      plot_bgcolor="rgba(15, 23, 42, 0.55)",
      font=dict(color="#e2e8f0"),
      margin=dict(l=12, r=12, t=42, b=12),
      hovermode="x unified",
  )
  fig.update_xaxes(gridcolor="rgba(148,163,184,0.08)")
  fig.update_yaxes(title_text="Price (₹)", gridcolor="rgba(148,163,184,0.10)")
  st.plotly_chart(fig, use_container_width=True)

  st.markdown("### Live Macro, Commodity & Sentiment Signals")
  mac_cols = st.columns(4)
  mac_keys = ["vix", "usdinr", "crude", "sp500"]
  for idx, mk in enumerate(mac_keys):
    m_item = macro[mk]
    lvl_str = (
        f"{m_item['prefix']}{m_item['level']:,.2f}"
        if not np.isnan(m_item["level"])
        else "N/A"
    )
    mac_cols[idx].metric(
        m_item["label"], lvl_str, f"{m_item['pct_5d']:+.2f}% (5D)"
    )

  if headlines:
    with st.expander(
        f"Live Headlines & Sentiment Score ({avg_news_sent:+.2f})", expanded=False
    ):
      for h in headlines[:6]:
        st.markdown(
            f"<div class='news-pill'><b>[{h['score']:+.2f}]</b> {h['title']} <span style='color:#94a3b8; font-size:0.8rem;'>({h['source']})</span></div>",
            unsafe_allow_html=True,
        )

  st.markdown(
      """
      <div class="footer-bar">
        EQUITAS &nbsp;|&nbsp; EQUITY INTELLIGENCE PLATFORM &nbsp;|&nbsp; Understand. Analyse. Anticipate. &nbsp;•&nbsp; Created by Drishti Poddar.
      </div>
      """,
      unsafe_allow_html=True,
  )

  if auto_refresh:
    time.sleep(int(st.session_state.refresh_sec))
    st.rerun()


# ==============================================================================
# COMPARATIVE ANALYTICS (PRESERVED ENGINE WITH EQUITAS BRANDING)
# ==============================================================================
def render_comparative_analysis_page():
  st.markdown(
      """
      <div class="page-header">
        <div class="page-header-title">Comparative Analytics — Equity Comparator</div>
        <div class="page-header-sub">
          Side-by-side multi-stock evaluation across 1Y returns, 2025→2026 forecast accuracy, and forward regime simulations
        </div>
      </div>
      """,
      unsafe_allow_html=True,
  )

  default_basket = [
      t
      for t in ["DRREDDY.NS", "SUNPHARMA.NS", "TCS.NS", "HDFCBANK.NS"]
      if t in available_tickers
  ]
  c1, c2, c3 = st.columns([2.4, 1.0, 1.0])
  with c1:
    selected_basket = st.multiselect(
        "Select 2 or More NSE Stocks to Compare",
        options=available_tickers,
        default=default_basket[:3],
        key="comp_basket_ms",
    )
  with c2:
    comp_horizon = st.selectbox(
        "Forecast Horizon", [63, 126, 252], index=2, key="comp_horizon_sel"
    )
  with c3:
    st.markdown("<div style='padding-top:28px;'></div>", unsafe_allow_html=True)
    run_btn = st.button(
        "Run Comparative Engine",
        type="primary",
        use_container_width=True,
        key="comp_run_btn",
    )

  if len(selected_basket) < 2:
    st.warning("Select at least 2 stocks to run side-by-side comparison.")
    return

  if run_btn or st.session_state.comp_result is None:
    with st.spinner("Running multi-stock regime simulations..."):
      macro = fetch_live_macro_signals()
      st.session_state.comp_result = run_comparative_analysis(
          selected_basket,
          trained_tickers,
          macro,
          horizon_days=int(comp_horizon),
          paths_count=1200,
      )

  res = st.session_state.comp_result
  comp_df = res["table"]
  series_map = res["series"]

  st.dataframe(comp_df, hide_index=True, use_container_width=True)

  tab_hist, tab_fwd = st.tabs(
      ["Indexed 1Y Historical Performance (Base = 100)", "Forward Regime Projection"]
  )
  palette = ["#2dd4bf", "#a78bfa", "#f59e0b", "#38bdf8", "#10b981", "#f43f5e"]

  with tab_hist:
    fig_h = go.Figure()
    for i, (sym, s_obj) in enumerate(series_map.items()):
      idx_s = s_obj["indexed_1y"]
      fig_h.add_trace(
          go.Scatter(
              x=idx_s.index,
              y=idx_s.values,
              mode="lines",
              line=dict(color=palette[i % len(palette)], width=2.2),
              name=sym,
          )
      )
    fig_h.update_layout(
        title="Normalized 1-Year Total Price Return (Rebased to 100)",
        height=400,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15, 23, 42, 0.55)",
        font=dict(color="#e2e8f0"),
        hovermode="x unified",
    )
    fig_h.update_yaxes(
        title_text="Indexed Level (100 = Start)",
        gridcolor="rgba(148,163,184,0.10)",
    )
    st.plotly_chart(fig_h, use_container_width=True)

  with tab_fwd:
    fig_f = go.Figure()
    for i, (sym, s_obj) in enumerate(series_map.items()):
      norm_fwd = (s_obj["fwd_p50"] / max(s_obj["spot"], 1e-6)) * 100.0
      fig_f.add_trace(
          go.Scatter(
              x=s_obj["fwd_dates"],
              y=norm_fwd,
              mode="lines",
              line=dict(color=palette[i % len(palette)], width=2.3),
              name=f"{sym} Median",
          )
      )
    fig_f.update_layout(
        title=f"Normalized {comp_horizon}-Day Median Regime Forecast (Spot = 100)",
        height=400,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15, 23, 42, 0.55)",
        font=dict(color="#e2e8f0"),
        hovermode="x unified",
    )
    fig_f.update_yaxes(
        title_text="Projected Return Index (Spot = 100)",
        gridcolor="rgba(148,163,184,0.10)",
    )
    st.plotly_chart(fig_f, use_container_width=True)

  st.markdown(
      """
      <div class="footer-bar">
        EQUITAS &nbsp;|&nbsp; EQUITY INTELLIGENCE PLATFORM &nbsp;|&nbsp; Understand. Analyse. Anticipate. &nbsp;•&nbsp; Created by Drishti Poddar.
      </div>
      """,
      unsafe_allow_html=True,
  )


# ==============================================================================
# MAIN ROUTER
# ==============================================================================
render_top_navbar()

if st.session_state.active_page == "Market Overview":
  render_home_page()
elif st.session_state.active_page == "Equity Research":
  render_stock_deep_dive_page()
elif st.session_state.active_page == "Regime Intelligence":
  render_og_studio_page()
elif st.session_state.active_page == "Comparative Analytics":
  render_comparative_analysis_page()
