import base64
from datetime import datetime, timedelta, time as clock_time
from html import escape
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
        background: radial-gradient(circle at 75% 15%, light-dark(rgba(198,218,249,0.42),rgba(30, 58, 138, 0.22)) 0%, light-dark(#f4f7fb,#050811) 55%), light-dark(#f4f7fb,#050811);
        color: light-dark(#14213a,#f8fafc);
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
        background: linear-gradient(90deg, light-dark(rgba(255,255,255,0.96),rgba(8, 13, 26, 0.96)) 0%, light-dark(rgba(255,255,255,0.96),rgba(15, 23, 42, 0.94)) 100%);
        border: 1px solid light-dark(rgba(71,85,105,0.224),rgba(148, 163, 184, 0.16));
        border-radius: 14px;
        padding: 10px 18px;
        margin-bottom: 18px;
        box-shadow: 0 8px 28px light-dark(rgba(43,65,97,0.059),rgba(2, 6, 23, 0.45));
      }
      [data-testid="stButton"] button[kind="primary"] {
        background: linear-gradient(110deg, #6545d8, #7845df) !important;
        border-color: light-dark(#6843be,#a78bfa) !important;
        color: white !important;
      }
      [data-testid="stButton"] button[kind="secondary"] {
        background: light-dark(#ffffff,#101827) !important;
        border-color: light-dark(#cbd5e1,#334155) !important;
        color: light-dark(#263449,#e2e8f0) !important;
      }
      [data-testid="stButton"] button:hover { border-color: light-dark(#087f77,#2dd4bf) !important; }
      .brand-title {
        font-size: 1.38rem;
        font-weight: 700;
        letter-spacing: 0.06em;
        background: linear-gradient(90deg, light-dark(#6843be,#a78bfa) 0%, light-dark(#087f77,#2dd4bf) 100%);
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
        color: light-dark(#52647b,#94a3b8);
        -webkit-text-fill-color: light-dark(#52647b,#94a3b8);
        margin-top: 2px;
      }
      .hero-stage {
        background: linear-gradient(135deg, light-dark(rgba(255,255,255,0.96),rgba(13, 20, 38, 0.92)) 0%, light-dark(rgba(255,255,255,0.96),rgba(8, 12, 24, 0.96)) 100%);
        border: 1px solid rgba(167, 139, 250, 0.24);
        border-radius: 18px;
        padding: 28px 32px;
        margin-bottom: 24px;
        box-shadow: 0 14px 40px light-dark(rgba(43,65,97,0.072),rgba(2, 6, 23, 0.55));
      }
      .hero-descriptor {
        font-size: 0.76rem;
        font-weight: 700;
        letter-spacing: 0.18em;
        color: light-dark(#087f77,#2dd4bf);
        margin-bottom: 6px;
      }
      .hero-main-title {
        font-size: 3.1rem;
        font-weight: 700;
        letter-spacing: 0.04em;
        margin: 0 0 6px 0;
        line-height: 1.05;
      }
      .hero-accent-purple { color: light-dark(#6843be,#a78bfa); }
      .hero-accent-teal { color: light-dark(#087f77,#2dd4bf); }
      .hero-tagline {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.2rem;
        font-weight: 600;
        color: light-dark(#263449,#e2e8f0);
        margin-bottom: 12px;
      }
      .hero-desc {
        color: light-dark(#52647b,#94a3b8);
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
        color: light-dark(#334155,#cbd5e1);
      }
      .index-card {
        background: light-dark(rgba(255,255,255,0.96),rgba(15, 23, 42, 0.82));
        border: 1px solid light-dark(rgba(71,85,105,0.252),rgba(148, 163, 184, 0.18));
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
        color: light-dark(#52647b,#94a3b8);
      }
      .index-val {
        font-size: 1.28rem;
        font-weight: 700;
        color: light-dark(#14213a,#f8fafc);
        margin-top: 2px;
      }
      .index-pos { color: light-dark(#08794f,#10b981); font-weight: 700; font-size: 0.92rem; }
      .index-neg { color: light-dark(#bd2346,#f43f5e); font-weight: 700; font-size: 0.92rem; }
      .suite-heading {
        font-size: 1.15rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        color: light-dark(#14213a,#f8fafc);
        margin-top: 8px;
      }
      .suite-sub {
        font-size: 0.88rem;
        color: light-dark(#52647b,#94a3b8);
        margin-bottom: 16px;
      }
      .mod-card {
        background: light-dark(rgba(255,255,255,0.96),rgba(13, 20, 38, 0.88));
        border-radius: 14px;
        padding: 20px;
        min-height: 290px;
        margin-bottom: 10px;
        border: 1px solid light-dark(rgba(71,85,105,0.224),rgba(148, 163, 184, 0.16));
      }
      .mod-card.teal { border-top: 3px solid light-dark(#087f77,#2dd4bf); }
      .mod-card.purple { border-top: 3px solid light-dark(#6843be,#a78bfa); }
      .mod-card.amber { border-top: 3px solid light-dark(#a16207,#f59e0b); }
      .mod-title { font-size: 1.02rem; font-weight: 700; color: light-dark(#14213a,#f8fafc); }
      .mod-sub-teal { font-size: 0.78rem; font-weight: 600; color: light-dark(#087f77,#2dd4bf); }
      .mod-sub-purple { font-size: 0.78rem; font-weight: 600; color: light-dark(#6843be,#a78bfa); }
      .mod-sub-amber { font-size: 0.78rem; font-weight: 600; color: light-dark(#925a07,#fbbf24); }
      .mod-copy {
        font-size: 0.86rem;
        color: light-dark(#334155,#cbd5e1);
        line-height: 1.5;
        margin: 14px 0;
      }
      .feat-grid {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 7px 10px;
        font-size: 0.78rem;
        color: light-dark(#52647b,#94a3b8);
      }
      .creator-box {
        background: light-dark(rgba(255,255,255,0.96),rgba(13, 20, 38, 0.85));
        border: 1px solid light-dark(rgba(71,85,105,0.224),rgba(148, 163, 184, 0.16));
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
        background: linear-gradient(90deg, light-dark(rgba(255,255,255,0.96),rgba(15, 23, 42, 0.92)) 0%, light-dark(rgba(255,255,255,0.96),rgba(11, 17, 32, 0.96)) 100%);
        border: 1px solid rgba(167, 139, 250, 0.22);
        border-radius: 14px;
        padding: 18px 24px;
        margin-bottom: 18px;
      }
      .page-header-title {
        font-size: 1.45rem;
        font-weight: 700;
        color: light-dark(#14213a,#f8fafc);
      }
      .page-header-sub {
        font-size: 0.86rem;
        color: light-dark(#52647b,#94a3b8);
        margin-top: 4px;
      }
      .crw-header {
        background: linear-gradient(135deg, light-dark(rgba(255,255,255,0.96),rgba(13, 20, 38, 0.96)) 0%, light-dark(rgba(255,255,255,0.96),rgba(9, 14, 28, 0.98)) 100%);
        border: 1px solid rgba(167, 139, 250, 0.28);
        border-left: 4px solid light-dark(#087f77,#2dd4bf);
        border-radius: 14px;
        padding: 20px 24px;
        margin-top: 8px;
        margin-bottom: 14px;
        box-shadow: 0 10px 30px light-dark(rgba(43,65,97,0.065),rgba(2, 6, 23, 0.5));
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
        background: light-dark(rgba(255,255,255,0.96),rgba(15, 23, 42, 0.95));
        border: 1px solid light-dark(rgba(71,85,105,0.308),rgba(148, 163, 184, 0.22));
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
        color: light-dark(#087f77,#2dd4bf);
        background: rgba(45, 212, 191, 0.10);
      }
      .crw-co-name {
        font-family: 'Space Grotesk', sans-serif !important;
        font-size: 1.55rem !important;
        font-weight: 700 !important;
        color: light-dark(#14213a,#f8fafc) !important;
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
        color: light-dark(#5b21b6,#ddd6fe);
        font-size: 0.75rem;
        font-weight: 700;
        padding: 2px 9px;
        border-radius: 6px;
      }
      .crw-badge-bse {
        background: rgba(56, 189, 248, 0.12);
        border: 1px solid rgba(56, 189, 248, 0.32);
        color: light-dark(#075985,#bae6fd);
        font-size: 0.75rem;
        font-weight: 600;
        padding: 2px 9px;
        border-radius: 6px;
      }
      .crw-badge-sector {
        background: rgba(45, 212, 191, 0.12);
        border: 1px solid rgba(45, 212, 191, 0.34);
        color: light-dark(#115e59,#99f6e4);
        font-size: 0.75rem;
        font-weight: 600;
        padding: 2px 9px;
        border-radius: 6px;
      }
      .crw-short-desc {
        font-size: 0.84rem;
        color: light-dark(#52647b,#94a3b8);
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
        color: light-dark(#14213a,#f8fafc);
        line-height: 1.1;
      }
      .crw-delta-pos {
        color: light-dark(#08794f,#10b981);
        font-weight: 700;
        font-size: 0.9rem;
        margin-top: 4px;
      }
      .crw-delta-neg {
        color: light-dark(#bd2346,#f43f5e);
        font-weight: 700;
        font-size: 0.9rem;
        margin-top: 4px;
      }
      .crw-sub-pills {
        display: flex;
        justify-content: flex-end;
        gap: 12px;
        font-size: 0.78rem;
        color: light-dark(#52647b,#94a3b8);
        margin-top: 8px;
      }
      .crw-range-wrap {
        margin-top: 10px;
      }
      .crw-range-labels {
        display: flex;
        justify-content: space-between;
        font-size: 0.72rem;
        color: light-dark(#52647b,#94a3b8);
        margin-bottom: 4px;
      }
      .crw-range-track {
        position: relative;
        height: 6px;
        background: light-dark(rgba(71,85,105,0.308),rgba(148, 163, 184, 0.22));
        border-radius: 999px;
      }
      .crw-range-dot {
        position: absolute;
        top: -3px;
        width: 12px;
        height: 12px;
        border-radius: 50%;
        background: light-dark(#087f77,#2dd4bf);
        border: 2px solid light-dark(#f4f7fb,#050811);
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
        background: light-dark(rgba(255,255,255,0.96),rgba(13, 20, 38, 0.9));
        border: 1px solid light-dark(rgba(71,85,105,0.224),rgba(148, 163, 184, 0.16));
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
        color: light-dark(#52647b,#94a3b8);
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
        background: light-dark(rgba(71,85,105,0.252),rgba(148, 163, 184, 0.18));
        color: light-dark(#334155,#cbd5e1);
        font-size: 0.64rem;
        text-transform: lowercase;
      }
      .crw-snap-val {
        font-size: 1.02rem;
        font-weight: 700;
        color: light-dark(#14213a,#f8fafc);
        margin-top: 4px;
      }
      .crw-sticky-nav {
        position: sticky;
        top: 0;
        z-index: 99;
        background: light-dark(rgba(255,255,255,0.96),rgba(8, 13, 26, 0.95));
        backdrop-filter: blur(10px);
        border: 1px solid light-dark(rgba(71,85,105,0.252),rgba(148, 163, 184, 0.18));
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
        color: light-dark(#334155,#cbd5e1) !important;
        text-decoration: none !important;
        font-size: 0.82rem;
        font-weight: 600;
        padding: 3px 8px;
        border-radius: 6px;
        transition: all 0.15s ease;
      }
      .crw-nav-link:hover {
        color: light-dark(#087f77,#2dd4bf) !important;
        background: rgba(45, 212, 191, 0.12);
      }
      .crw-sec-heading {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.22rem;
        font-weight: 700;
        color: light-dark(#14213a,#f8fafc);
        margin-top: 22px;
        padding-top: 12px;
        border-top: 1px solid light-dark(rgba(71,85,105,0.196),rgba(148, 163, 184, 0.14));
      }
      .crw-sec-sub {
        font-size: 0.83rem;
        color: light-dark(#52647b,#94a3b8);
        margin-bottom: 12px;
      }
      .crw-perf-box {
        background: light-dark(rgba(255,255,255,0.96),rgba(13, 20, 38, 0.9));
        border: 1px solid light-dark(rgba(71,85,105,0.224),rgba(148, 163, 184, 0.16));
        border-radius: 12px;
        padding: 14px 16px;
      }
      .crw-perf-row {
        display: flex;
        justify-content: space-between;
        font-size: 0.83rem;
        padding: 6px 0;
        border-bottom: 1px solid light-dark(rgba(71,85,105,0.112),rgba(148, 163, 184, 0.08));
      }
      .crw-event-card {
        background: light-dark(rgba(255,255,255,0.96),rgba(13, 20, 38, 0.88));
        border: 1px solid light-dark(rgba(71,85,105,0.210),rgba(148, 163, 184, 0.15));
        border-radius: 10px;
        padding: 11px 14px;
        margin-bottom: 9px;
      }
      .crw-news-anchor {
        color: light-dark(#263449,#e2e8f0) !important;
        text-decoration: none !important;
        font-size: 0.88rem;
        font-weight: 600;
        line-height: 1.4;
      }
      .crw-news-anchor:hover {
        color: light-dark(#087f77,#2dd4bf) !important;
        text-decoration: underline !important;
      }
      .insight-card {
        background: light-dark(rgba(255,255,255,0.96),rgba(15, 23, 42, 0.85));
        border-radius: 10px;
        padding: 12px 16px;
        margin: 10px 0 14px 0;
        font-size: 0.88rem;
        color: light-dark(#263449,#e2e8f0);
      }
      .insight-card.pos { border-left: 4px solid light-dark(#08794f,#10b981); }
      .insight-card.warn { border-left: 4px solid light-dark(#a16207,#f59e0b); }
      .news-pill {
        background: light-dark(rgba(255,255,255,0.96),rgba(15, 23, 42, 0.8));
        border: 1px solid light-dark(rgba(71,85,105,0.196),rgba(148, 163, 184, 0.14));
        border-radius: 8px;
        padding: 8px 12px;
        margin-bottom: 6px;
        font-size: 0.84rem;
      }
      .footer-bar {
        text-align: center;
        font-size: 0.78rem;
        color: light-dark(#52647b,#64748b);
        margin-top: 32px;
        padding-top: 14px;
        border-top: 1px solid light-dark(rgba(71,85,105,0.196),rgba(148, 163, 184, 0.14));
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

  return pd.DataFrame(columns=["stock", "volume", "sector", "stock_ret", "sec_ret"])


@st.cache_data(ttl=120)
def fetch_benchmark_snapshot() -> dict:
  snap = {
      "nifty": {"val": np.nan, "chg": np.nan},
      "sensex": {"val": np.nan, "chg": np.nan},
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


@st.cache_data(ttl=45)
def fetch_ohlcv_history(ticker: str, period: str = "max", interval: str = "1d", start=None, end=None) -> pd.DataFrame:
  try:
    query = {"start": start, "end": end} if start is not None else {"period": period}
    df = yf.Ticker(ticker).history(**query, interval=interval, auto_adjust=False, timeout=10)
    if df is not None and not df.empty:
      keep = [
          c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns
      ]
      out = df[keep].dropna().copy()
      idx = pd.to_datetime(out.index)
      if idx.tz is not None:
        idx = idx.tz_convert("Asia/Kolkata").tz_localize(None)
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
    if df.empty:
      continue
    raw_daily = fetch_ohlcv_history(sym, period="1y")
    if raw_daily.empty:
      continue
    spot_val = fetch_live_spot(sym, float(raw_daily["Close"].iloc[-1]))

    tail_1y = df["stock"].tail(252).copy()
    tail_1y.iloc[-1] = spot_val
    start_1y = float(raw_daily["Close"].iloc[0])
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
        "actual_1y": raw_daily["Close"],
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
        "1Y Price Return (%)": round(ret_1y, 2),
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
      "missing": [sym for sym in tickers if sym not in series_store],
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


EQ_STYLE = '<style>\n@import url(\'https://fonts.googleapis.com/css2?family=Libre+Baskerville:wght@400;700&family=Inter:wght@400;500;600;700&display=swap\');\n[data-testid="stMainBlockContainer"], .block-container {padding-top:3.25rem!important;padding-bottom:1rem!important;max-width:1700px!important;padding-left:2rem!important;padding-right:2rem!important;}\n[data-testid="stHeader"] {background:light-dark(#ffffff,#090e19)!important;}\n.st-key-equitas_nav {position:sticky;top:3.5rem;z-index:99;background:light-dark(#ffffff,#0b111d);border-bottom:1px solid light-dark(rgba(71,85,105,.07),rgba(148,163,184,.09));padding:7px 0;}\n.st-key-equitas_nav button {min-height:38px!important;font-size:13px!important;white-space:normal;}\n.eqhero {position:relative;overflow:hidden;min-height:230px;padding:20px 30px;border-bottom:1px solid light-dark(rgba(71,85,105,.07),rgba(148,163,184,.09));background:linear-gradient(90deg,light-dark(#f0f5fc,#0a111d) 38%,light-dark(#f5f8fce6,#0a111dcc) 65%,light-dark(#e7f0ff55,#0a111d00)),url(data:image/webp;base64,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) right center/auto 100% no-repeat,light-dark(#f0f5fc,#0a111d);}\n.eqhero h1 {font-family:Georgia,serif!important;font-size:clamp(42px,5vw,76px);line-height:1.03;margin:8px 0 12px;color:light-dark(#14213a,#f5f5fa);padding:0;}\n.eqhero p {font-size:14px;line-height:1.7;max-width:660px;margin:12px 0;color:light-dark(#334155,#d5deec);}\n.eqhero .eqtag {font-family:Georgia,serif;font-size:21px;font-style:italic;}\n.eqmarket {position:absolute;left:53%;top:24px;background:light-dark(#f5f8fce6,#0a111dcc);padding:10px 15px;border-left:1px solid light-dark(#087f77,#2dd4bf);font-size:14px;line-height:2;}\n.eqsection {font-family:Georgia,serif;font-weight:bold;font-size:21px;border-left:3px solid light-dark(#6843be,#a78bfa);padding-left:12px;margin-top:18px;}\n.eqmodule {position:relative;min-height:216px;padding:13px 14px 5px;overflow:hidden;}\n.eqmodule h3 {font-family:Georgia,serif!important;font-size:18px!important;margin:0!important;padding:0!important;}\n.eqmodule p {font-size:13px;line-height:1.45;margin:10px 0;color:light-dark(#334155,#dce5f2);}\n.eqfeatures {display:grid;grid-template-columns:1fr 1fr;gap:8px 6px;font-size:11.5px;line-height:1.6;}\n.eqart {float:right;width:28%;height:54px;object-fit:cover;opacity:.8;margin-left:6px;}\n.st-key-eqcard0,.st-key-eqcard1,.st-key-eqcard2 {background:light-dark(#ffffff,#101827);border-radius:10px;padding:3px 8px 8px;}\n.st-key-eqcard0 {border:1px solid light-dark(#087f77,#2dd4bf);}.st-key-eqcard1 {border:1px solid light-dark(#6843be,#a78bfa);}.st-key-eqcard2 {border:1px solid light-dark(#b08025,#d6a03c);}\n.st-key-eqcard0 button,.st-key-eqcard1 button,.st-key-eqcard2 button {border-radius:22px!important;min-height:34px!important;}\n.eqcreator {display:flex;align-items:center;gap:20px;padding:12px 18px;border:1px solid light-dark(#d4c8ec,#42416b);border-left:4px solid light-dark(#6843be,#a78bfa);border-radius:10px;background:linear-gradient(110deg,light-dark(#f4f0ff,#17182b),light-dark(#eaf1fb,#101e34));font-size:13px;line-height:1.5;}\n@media(max-width:900px){.eqmarket{position:static;width:max-content;margin-top:10px}.eqhero{padding:15px}.eqcreator{flex-wrap:wrap}.eqfeatures{grid-template-columns:1fr}}\n .eqmodule .mod-title {font-family:Georgia,serif!important;font-size:16px!important;} .eqmodule .mod-copy {font-size:13px!important;line-height:1.7!important;margin:16px 0!important;} .creator-box {margin-top:22px!important;padding:12px 18px!important;} .footer-bar {margin-top:16px!important;padding:8px 5px!important;} \n.eqmodule .mod-title {line-height:1.4;}\n.eqmodule :is(.mod-sub-teal,.mod-sub-purple,.mod-sub-amber) {margin-top:6px;line-height:1.5;}\n.st-key-eqcard0 [data-testid="stButton"],.st-key-eqcard1 [data-testid="stButton"],.st-key-eqcard2 [data-testid="stButton"] {margin-top:8px;}\n\n/* Equal-height analytical suite: scoped to the three home cards only. */\n@media (min-width: 641px) {\n  [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"] .st-key-eqcard0) {\n    align-items: stretch !important;\n  }\n  [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"] .st-key-eqcard0) > [data-testid="stColumn"] {\n    display: flex !important;\n    flex-direction: column;\n    align-self: stretch !important;\n    min-width: 0;\n  }\n  [data-testid="stColumn"] :is([data-testid="stVerticalBlock"], [data-testid="stLayoutWrapper"], [data-testid="stVerticalBlockBorderWrapper"]):has(.eqmodule) {\n    display: flex;\n    flex-direction: column;\n    flex: 1 1 auto;\n    min-width: 0;\n  }\n  :is(.st-key-eqcard0, .st-key-eqcard1, .st-key-eqcard2) {\n    display: flex;\n    flex-direction: column;\n    flex: 1 1 auto;\n    min-width: 0;\n  }\n  :is(.st-key-eqcard0, .st-key-eqcard1, .st-key-eqcard2) > :is([data-testid="stElementContainer"], [data-testid="stLayoutWrapper"]):has([data-testid="stButton"]),\n  :is(.st-key-eqcard0, .st-key-eqcard1, .st-key-eqcard2) [data-testid="stVerticalBlock"] > :is([data-testid="stElementContainer"], [data-testid="stLayoutWrapper"]):has([data-testid="stButton"]) {\n    margin-top: auto !important;\n    padding-top: 8px;\n  }\n  .eqmodule .eqmodule-heading {\n    min-height: 4.25rem;\n  }\n  .eqmodule .mod-copy {\n    min-height: 3lh;\n  }\n}\n\n/* Theme-aware application surfaces. Do not set color-scheme: Streamlit owns it. */\n.stApp {background-color: light-dark(#f4f7fb,#050811) !important; color: light-dark(#14213a,#f8fafc);}\n[data-testid="stMain"] {background: transparent !important;}\n.eqhero {color: light-dark(#14213a,#f8fafc);}\n.eqmarket {border-radius:4px;}\n.eqart {border-radius:4px;}\n.stApp :is([data-testid="stWidgetLabel"], [data-testid="stMetricLabel"], [data-testid="stMetricValue"], [data-testid="stRadio"], [data-testid="stCheckbox"], [data-testid="stSelectbox"], [data-testid="stTextInput"], [data-testid="stMultiSelect"]) {color: light-dark(#14213a,#f8fafc);}\n/* Native controls use Streamlit\'s configured theme, with branded tab highlight. */\n.stApp [data-baseweb="tab"][aria-selected="true"] {color:light-dark(#6843be,#a78bfa);}\n.stApp [data-baseweb="tab-highlight"] {background-color:light-dark(#6843be,#a78bfa);}\n.stApp [data-testid="stExpander"] details {border-color:light-dark(#cbd5e1,#334155);}\n.stApp [data-testid="stExpander"] summary {color:light-dark(#14213a,#f8fafc);}\n\n/* Light-mode artwork refinement. The dark artwork, dimensions and layout are retained. */\n.eqhero::before {\n  content: ""; position: absolute; right: 0; top: 0; bottom: 0;\n  aspect-ratio: 335 / 294; pointer-events: none;\n  background: linear-gradient(90deg, light-dark(#f2f6fc,transparent) 0%,\n    light-dark(rgba(242,246,252,.92),transparent) 10%,\n    light-dark(rgba(242,246,252,.40),transparent) 34%,\n    transparent 65%);\n}\n.eqhero > :not(.eqmarket) {position:relative;z-index:1;}\n.eqhero .eqmarket {z-index:1;}\n.eqmodule .eqart {position:relative;display:block;overflow:hidden;}\n.eqart .eqart-original {display:block;width:100%;height:100%;object-fit:cover;}\n.eqart::before, .eqart::after {content:"";position:absolute;inset:0;pointer-events:none;}\n.eqart::before {background:light-dark(#fff,transparent);}\n.eqart::after {mask-size:contain;mask-position:center;mask-repeat:no-repeat;}\n.st-key-eqcard0 .eqart::after {mask-image:url("data:image/svg+xml,%3Csvg%20xmlns%3D%22http%3A%2F%2Fwww.w3.org%2F2000%2Fsvg%22%20viewBox%3D%220%200%20160%2080%22%3E%3Cg%20stroke%3D%22white%22%20stroke-width%3D%222%22%20stroke-linecap%3D%22round%22%3E%3Cpath%20d%3D%22M10%2051V75%22%2F%3E%3Crect%20x%3D%227%22%20y%3D%2257%22%20width%3D%226%22%20height%3D%2212%22%20rx%3D%221%22%20fill%3D%22white%22%2F%3E%3Cpath%20d%3D%22M21%2043V67%22%2F%3E%3Crect%20x%3D%2218%22%20y%3D%2249%22%20width%3D%226%22%20height%3D%2212%22%20rx%3D%221%22%20fill%3D%22white%22%2F%3E%3Cpath%20d%3D%22M32%2047V71%22%2F%3E%3Crect%20x%3D%2229%22%20y%3D%2253%22%20width%3D%226%22%20height%3D%2212%22%20rx%3D%221%22%20fill%3D%22white%22%2F%3E%3Cpath%20d%3D%22M43%2033V57%22%2F%3E%3Crect%20x%3D%2240%22%20y%3D%2239%22%20width%3D%226%22%20height%3D%2212%22%20rx%3D%221%22%20fill%3D%22white%22%2F%3E%3Cpath%20d%3D%22M54%2040V64%22%2F%3E%3Crect%20x%3D%2251%22%20y%3D%2246%22%20width%3D%226%22%20height%3D%2212%22%20rx%3D%221%22%20fill%3D%22white%22%2F%3E%3Cpath%20d%3D%22M65%2023V47%22%2F%3E%3Crect%20x%3D%2262%22%20y%3D%2229%22%20width%3D%226%22%20height%3D%2212%22%20rx%3D%221%22%20fill%3D%22white%22%2F%3E%3Cpath%20d%3D%22M76%2028V52%22%2F%3E%3Crect%20x%3D%2273%22%20y%3D%2234%22%20width%3D%226%22%20height%3D%2212%22%20rx%3D%221%22%20fill%3D%22white%22%2F%3E%3Cpath%20d%3D%22M87%2015V39%22%2F%3E%3Crect%20x%3D%2284%22%20y%3D%2221%22%20width%3D%226%22%20height%3D%2212%22%20rx%3D%221%22%20fill%3D%22white%22%2F%3E%3Cpath%20d%3D%22M98%2026V50%22%2F%3E%3Crect%20x%3D%2295%22%20y%3D%2232%22%20width%3D%226%22%20height%3D%2212%22%20rx%3D%221%22%20fill%3D%22white%22%2F%3E%3Cpath%20d%3D%22M109%2011V35%22%2F%3E%3Crect%20x%3D%22106%22%20y%3D%2217%22%20width%3D%226%22%20height%3D%2212%22%20rx%3D%221%22%20fill%3D%22white%22%2F%3E%3Cpath%20d%3D%22M120%2016V40%22%2F%3E%3Crect%20x%3D%22117%22%20y%3D%2222%22%20width%3D%226%22%20height%3D%2212%22%20rx%3D%221%22%20fill%3D%22white%22%2F%3E%3Cpath%20d%3D%22M131%204V28%22%2F%3E%3Crect%20x%3D%22128%22%20y%3D%2210%22%20width%3D%226%22%20height%3D%2212%22%20rx%3D%221%22%20fill%3D%22white%22%2F%3E%3Cpath%20d%3D%22M142%2010V34%22%2F%3E%3Crect%20x%3D%22139%22%20y%3D%2216%22%20width%3D%226%22%20height%3D%2212%22%20rx%3D%221%22%20fill%3D%22white%22%2F%3E%3Cpath%20d%3D%22M153%20-1V23%22%2F%3E%3Crect%20x%3D%22150%22%20y%3D%225%22%20width%3D%226%22%20height%3D%2212%22%20rx%3D%221%22%20fill%3D%22white%22%2F%3E%3C%2Fg%3E%3C%2Fsvg%3E");background:light-dark(#087f77,transparent);}\n.st-key-eqcard1 .eqart::after {mask-image:url("data:image/svg+xml,%3Csvg%20xmlns%3D%22http%3A%2F%2Fwww.w3.org%2F2000%2Fsvg%22%20viewBox%3D%220%200%20160%2080%22%3E%3Cpath%20d%3D%22M5%2068%20Q70%2051%20155%206%20L155%2076%20Q70%2068%205%2068Z%22%20fill%3D%22white%22%20opacity%3D%22.17%22%2F%3E%3Cpath%20d%3D%22M5%2068%20Q75%2048%20155%2024%20L155%2064%20Q75%2062%205%2068Z%22%20fill%3D%22white%22%20opacity%3D%22.36%22%2F%3E%3Cg%20fill%3D%22none%22%20stroke%3D%22white%22%20stroke-width%3D%222%22%20stroke-linecap%3D%22round%22%3E%3Cpath%20d%3D%22M5%2068%20Q70%2051%20155%206%22%2F%3E%3Cpath%20d%3D%22M5%2068%20Q75%2048%20155%2024%22%2F%3E%3Cpath%20d%3D%22M5%2068%20Q75%2054%20155%2042%22%20stroke-dasharray%3D%224%204%22%2F%3E%3C%2Fg%3E%3C%2Fsvg%3E");background:light-dark(#6843be,transparent);}\n.st-key-eqcard2 .eqart::after {mask-image:url("data:image/svg+xml,%3Csvg%20xmlns%3D%22http%3A%2F%2Fwww.w3.org%2F2000%2Fsvg%22%20viewBox%3D%220%200%20160%2080%22%3E%3Cg%20fill%3D%22none%22%20stroke%3D%22white%22%20stroke-width%3D%222.3%22%20stroke-linejoin%3D%22round%22%20stroke-linecap%3D%22round%22%3E%3Cpath%20d%3D%22M4%2066L15%2058%2025%2063%2037%2044%2048%2050%2060%2038%2073%2044%2085%2028%2098%2035%20112%2020%20124%2025%20139%2012%20155%206%22%2F%3E%3Cpath%20d%3D%22M4%2075L15%2069%2025%2072%2037%2060%2048%2066%2060%2051%2073%2058%2085%2044%2098%2049%20112%2036%20124%2043%20139%2027%20155%2019%22%20opacity%3D%22.55%22%2F%3E%3C%2Fg%3E%3C%2Fsvg%3E");background:light-dark(#a16207,transparent);}\n\n/* Subtle separators, compact top gap and full-height responsive tables. */\n.stApp .crw-sec-heading,.stApp .footer-bar {border-top-color:light-dark(rgba(71,85,105,.07),rgba(148,163,184,.09)) !important;}\n.stApp hr {border-color:light-dark(rgba(71,85,105,.07),rgba(148,163,184,.09)) !important;}\n.stApp .crw-perf-row {border-bottom-color:light-dark(rgba(71,85,105,.06),rgba(148,163,184,.07)) !important;}\n.stApp .page-header {margin-bottom:22px;}\n.stApp .eq-comparison-header {margin-bottom:26px;}\n.stApp .eq-comparison-header .page-header-sub {margin-top:10px;line-height:1.6;}\n.eq-full-table {width:100%;border-collapse:separate;border-spacing:0;table-layout:fixed;font-family:Inter,sans-serif;font-size:13px;margin:0 0 14px;color:light-dark(#14213a,#e2e8f0);background:light-dark(#fff,#0c1422);border:1px solid light-dark(#dce4ef,#253246);border-radius:10px;}\n.eq-full-table th,.eq-full-table td {padding:10px 12px;white-space:normal;overflow-wrap:anywhere;word-break:normal;border:0;border-bottom:1px solid light-dark(#e8edf4,#1e293b);vertical-align:middle;line-height:1.45;}\n.eq-full-table thead th {background:light-dark(#eff4fa,#162133);color:light-dark(#334155,#cbd5e1);font-weight:600;text-align:left;}\n.eq-full-table tbody tr:last-child td,.eq-full-table tbody tr:last-child th {border-bottom:0;}\n.eq-full-table tbody tr:nth-child(even) {background:light-dark(#f8fafc,#101a29);}\n.eq-full-table tbody th {text-align:left;font-weight:500;}\n.eq-full-table td.eq-num {text-align:right;font-variant-numeric:tabular-nums;}\n.eq-full-table .eq-pos {color:light-dark(#08794f,#34d399);}.eq-full-table .eq-neg {color:light-dark(#bd2346,#fb7185);}\n.eq-full-table .eq-muted {color:light-dark(#64748b,#94a3b8);}\n.eq-full-table.eq-compare th:first-child {width:28%;}\n@media(max-width:700px) {.eq-full-table th,.eq-full-table td {padding:6px 4px;font-size:11px;} .eq-full-table.eq-compare th:first-child {width:30%;}}\n</style>'
EQ_ART = ['UklGRlwFAABXRUJQVlA4IFAFAACQGgCdASpsAEwAPjEUiEKiISEYq8zAIAMEoAzxqu+bRZn7x+FujDQb2mfi/tN7VG3V8wHkvfqr7lv1s9gD9GOtg9B/pW/KZrL4vf+q4vZcv6/zr+pfP74yGGQWXP/PzpjmpMJnQynlegHdayRMuDFA36Eb5u5PahN0K2H0C2yl4iqP9okOA5DSCtLmne9J9cXKgf1bnG56hL/HEecAudmRTq95aqLiYvu840H+o4OqSoaBgJEuJgHJ+zdJsNw+RF7hjfPjKawJxfopkmSRtBwaFZUDqFxf9YSceE2qAAD+/rhw3+EE/btGX/TMrOv25N1U0wxPGiAE5MTp5YPua1ZEUWuD+ml0hW/Mp/Yw5q3TTwKB+iwYRTENY3J7d86qXnfKNGp9FmJy5V4xZ0P8q+wc2WdNrw2MJ6IMA4IfMyV/xpR7nslpBjR0FSJieeYwGLY4Yzh1Kk6VRCu5JO1I3NyQ7D/Ah3avhTBCB/B5Xj9LHrnOj1b7FGszQ/g0ejrBT1rD/27QGHGM1Yae7mxUhnSujfoIdHv0V4+A6dE372HjGdmpwU1Pp8SH467JO4h/Xlrxgbn/zHvL2H9Dnl2KiRKaQl30c6HtXfrSUOE2yz0RfWtl/uf+kdKIPXVFwwDfQq4w0tsokd1ADB2RS53MnTvES55sJBu9BgPTHWXsaO/N/2KWXsxdKXVA8bUZwzxqYINR/jVwRaUImnbKyFC9xKFSmKfg7V2cN5wio2NGID3vf85JQp82ZGpsUD8Yxa8sTPYQvh7VkqIuapLY0S8lT9AD2Udhff/tTAZ7revL3ICO7c8wHvuIiiEPjQ9su2/w4RlYr+2apxTqxaVbz41CsDLZNx0dbA5njbg1bV0MREfnWp1adEP2UUzN8N4g/Vy2Lb5Phbr2Kog/0pBKK2Q042LUoipbfed9rODhhUPiaBYxiU4cMOtK3FhoZZIMHuH7Ni7JfhaeZLOd+ENKF+XO/CIv8xSb33FflXJ6X8H4dbW1L8cpx7RHPSKx7kCZgMWCU8XBTvSteBsvEL8JGLPEwUdIZBz+AQ98+Yt4ZH7o+cJ5XLnE5TjgBId1VEhP/jVgF8uK48l722pAq7KDcMufUw4g0VKeDtYfkZWzairk5iqzAY425ypmehmPvYuObvdS8zS0i2yQ7W3CCZzspIe0XAD/1cfiXsJ17vOPUZMR+ZgKPO0RDl1gGOUGZNjHxrSkIqaF2uxny7rPyiSItLA4ZtMT7Gub7llxgImQm7dGayV8S+Mdl2/c4VoXndnYzhCctLh6gHS89OIZLU7lB7j9BAGQqESbR34hEXAiU5bTCzqy3pb9T7tmpdf1Pefu4pStBgyGo4Yc2BvXvQrVnIUhnBVReiA0r90lRdwG0ZbB/qEzu+kn9RneMhw6cCcc0Ir2E32C3qV8XnYeZ13bytu2J0iBghgp3QPgmL/IF/8QlOko8gz1lqzysbLjs3UVbRWf/ETiEA9QLDbTWHq+T5sMBtD77r5H4s6u9tOjauNhOH/ji9qB0rKcQ7k+8oL9uGhSlGirc0yO7b9ObJ24QOKCIWZgYAvWotMu1qbfJVv6nMd69avj+Q5eyr1/GoLtjbgDz8vmh62f/+PCMJOPAriA1Rtvdnz3XgISvsCijfLmlh6H+4lTWUdAu1/89itGY0Me0lSz2QbGl3aKGQN1+6k5YntZWJBE2Ybu+tuADY7S7wiTVkAOzo3nuBOyClBbBX6J2lAE/KWxSPZwjADG6w4CZOpcvqANGqMIsCe5k1/PhH06d1ntn3TIZ1TttmM63kPQMdJjAqP2ThCjxy0v6jVUYgAA', 'UklGRiwGAABXRUJQVlA4ICAGAADwGACdASqFAEwAPjEWikMiISETmZ18IAMEs4BkwC/WqgH4t6TML/8+Zqe/vELr2L/B/Itvg3If6jxHaVCZz45fpb2Bf5V/Y/+d1/P3J9mn9jTQedBcXOuGpErTB9AdnCdBSbVR8edTvBJysSKcG2gIC/lgmO4VE1I9/TJ/zHISVAA5vXUOUDBINfkcnePr9XGfHrNbtbmAINnr4uuU0bSB9o2gRJdZlpCzXknl/tYyUb+/k2r+Ss0QQrnr5XIUBn4ooBWF/jvF/Wai5iDAKefQAP7+UHf+1PqT6kUREA2SDgAdm+Pea4pB3TcX6ejQ9lvJ4nBk9aOHMvMn1CnojHu8KWLja1tosmVE2+Cn+mt7kkEkvjYfW2AnKK6JvmAYejP9JruCPpPF/zXtEDLvLJP+IOY8XdP0KMTfz3OR7G9vv7byrog//0Fln/6jXDnfJ+/dU/yNj4TCqffRqsrDEjVdjKEH4OzpXSeTxdMqozmKAU76O30k2w06goD0R45Qd05L7lFXhDqnciTZ0iDG37r3Vjb3YS1q/xdfBt9ZqfdQj839mNy64+kIhwC3JcjXTk2cTQNCWQ/GFyfTzHldD/7Xr1YHHmED436BhovpAs7LPFy0D4gZYII2bkTBAyZs/NPdw14b16evx3pJbeb6GoJEG4Nq2o6JDpun4Qd/bMoppAAckbPzWjgQ1sF9g0iQmUVWkYtBtQW9T0kMh/3qLYshe0tAKFjqEzI1O3q7zpy8TDMbAe83KrIMp9UnOqERz0KAFgi2XorUYL/qp1x7G90jWcKYkOF8BZ/shycJmHpEqCUVwN9sNc9/6NkRxX7VbFQlKD0E0Krtq+LFtu35+ajdskSRQepo/SV+7RmXn726z3Xu3E7wp9v+uDxptT6sKTdntfy9JVG6LU1Pv5DVNXKAKJ3ZCY15CL0wl1bbfOKPbqm8WXp7DP0tzrwNje6pVVKiUW4CH62DFd6bB001EcoKZIqAGmALioJ5bQuCStcU4VjpLP0oL6SDa+Oh7e4ZWsFByYfRq7HrNnMG1IjD9blhtyHXEdY9GfUn+w0F9fbq78UhmghYWg2zeLlHeqScyK2K8VOnDB/l/qi0ZXhR0vs6yJ7TZFQ5/e0yu7nzcNBhmNJ7N/BPQG3TOCliFnDb69vwwEztASt7iwgV+88vWlauqqS3PZZmIr2xSl5XtpzXMCgMvQa6JT+CEcMuMMzX8tJhJGmZwDSIf/PecaQqILRxZw9ZjXQEIjCdJw1MrPIM9yaBGuIPNneiHX+h9zUoozGb0T249rHO5EyhVZvERW/ux8iISDUx78umbkkcsLg8yLANt/+Wx4Xp01q6c3LqnUlX38wHmMHzOtqESps1PJ+AEFr/+5EzHLGT/LrFl6Vk9vsIrvyWEY43RaY5uX9sj+3uAzHDnFYK41NxNTWBZ4g1+SSoZ8wfrdrvKbqRxBn12pP8DbHFpnnCMhpYupixmfD6vWrdfg6pGvY3elzo3RbreEGz1Pmd+AR+qXP7k0+HQY2tYaDuLTyNbDfYGHpzB2L4pPpxX92jET97t1njuzaxNxIEj0wx5aM2WBEB/ONPjYgrKGxM0MRpxTgVWVxua/6LxtIjx58BdxLQntiwcXmqIGC8B0suSp3JJaLZO8PyXsGVX/mbwKEZJlqBvtX5mXc91PVT0xkC2GI+KJ6y1Inh5WObFKfTWM33WREkfk9f9Bj+o/d46qjc7mdXcK7uKYJ0PC9f10vdH8wHsh/2OTcoX8F5FoKDKCtWuAQ19vOiswwcCTNrqk7vadKsQ+TD5iRuma8R8SAr4ZmgHf4/U4xLVHsixi/HH0vCjMUBOaCysCzgztoLRhnI2tPmugcFwJe0rfZO02h1VUbRm64PoNRPP0+TVHDk/zhDGExWKzZdLGkdmI5bxyOKuPulTRjb9/Bq8z1lMCuL3szPraaQ8Sq3OwqhaDzWfFeEG+1Im3mZWiFd+dbGJ6yVjJYWdM5mshHPFUjmX/Mb4z40bNHJlFTLpUrS3Z/Veu8kAUFjBWzEQ8VcUWWWRo8CofP0GZb6pK3WBj53i5ZV0X3hpFQ6d2GYjLbxX9uqHP2q86A/PyAAAA==', 'UklGRnIJAABXRUJQVlA4IGYJAAAQKACdASqWAEwAPjEUiUKiISEWu23IIAMEsYbYAsG5wHdDQKMunHlfj6EFWFv1E92O258wH7O+r16Lv7r6gH9Q6hr0K/Nl/6v7nfCP+5X7Ze1JdAOlu85+zO7NajXXX+L8JLwL3iX8v/wvAh5/5gXsB9P/zf9T5Ee9D/Ov816t/67wKfBPYA/mH9z89n/J+7r2cfRH+0/xP5J/YH/L/6P/tPuT+bT1z/tL7Kv7VJPmRmRQL/i7EpugljDFB8RpxSjhnoLj9mHKFPghyOLAlhWfigYQz5PGO0EzIi6j3g2dZuCiTY4B49Vujgswva6ZnZ8jQBgmKt/iv/lngnaS1SdK9XOg3agblqcZuN+M5ivFfLjiwjgGI652JbbmWoLVNbhrXLl4SZF2xQ20LypT7h/nell8fBkKBR2ZXygsRCpR6MmpKHDOS3vg0AD+/nC45XocOF0Vsh+GlRcKuGPIBSpqSXVkA0k2GJuwNvKGEBM6TC7zhuNy0CE14+yBZsz3+GfPso/QCm1+yYQjrPXezlcZAAIlfOzXVvZlRNYATPT1dvfM/P8Hdwc3QK9YGLVI+M/4WUzGKwnkUTgJ9rOxObCt00f6gotxF8lzxh/5XHW5m5hffUmD67dZuyur2r/wtkuDb/qjdpEqzAfRx0WOqsmVirpXSAsj7OUNoy4cnuc4sp6Fb0kQ+9AYR74c7cU4twXDaWX+ssrXWuAxYzqAprLT9+nMJ/f0wCDdwzxui29Uos0Pcky7qvt8M6odavclI1PUPbjQ8v5uPygSQaCf7iiZ43EAZ5TI//X1awn7S5B3ff1WsH5cUqVzXVpJHn14/6NKsYUDErkffLtHbsT9H+w2KF4bYdIIcgN0cvYmPTrXXoJnn+AicbCIeVmXu+uwWP0Pz0dN+ys+aOlhVZUbCcTMES+8cov0RsWiibgdR+N0MEgmnQnVwV75S+ivaqf5MJNZ5yY41LPY/a6sgLH5z1S0fGSO76VRbUrefhcOOa6Gp4TEVzze1ovZbfHoFrxDqu9mmS/dbX1QXB/qScsJgsrzeb2fFWI6YTQ6iTM7ORjj7e7VStjva4htstoNMd7r60+N2/lXU8eD43kxaXspL8Xc38bb0JSJvGdGdC1Gr7dfOzAD494ABcoyseCnaciXcORvso0libbPG01XkFHrGZvqMVHbvBu5CrvY1tiljxWa8nPeNY1s2RX8M++Cj/lX87mfgK8OMthQ+uqrUAA8r8GcY7tmuhxg3mNL9evYgQPXEgoVy2+lBn0mf1CsK8wDdM68v/wn+eIGxeD5QtZQSrPhOmBIBEknSvbd2QhqkdysBrQ5W0DdTePZexOBTk4RIiNuKRfJ6bflXjifMKy6LzDqJCb2Z9tXG1GVZAf4xAM3L0b/WDaLpe9OeQ1ZYGV2605l42CzA6Aamz1Nw/CpaXDvbFaxdiiL1lzFtccTz30MNfE9ueJjrm0ZhCIGJfyhppr/kJjfjhg8otbMPME8jgo1AV8XSZb02aKgqJ7roq5L5rjEajAq+gi4EN/zQKgqbxyT52wjgfKc/sKD7UpLr1QHc8rchXUjXiLK0b5MJPKotmzNsdRqrqqi+L9L7nttPZzGNMyc1KL4IwPejlf+rzAD8hjJ/pn8/UtvUFFDDciJb0P55ZLvXTXfEyh2BbSaU2HJHiNLQ9UpBc3Bs2ef16l6NK10tyWMUtulq/zdxKqxytA8JQ+GwmVTIHH0CBZD7Btt/fuq9GjVClZK9nuBNLp3TMbhiNC3NAGmpB6VO3msYRnOmuuik+6ViIdA2ra9F324zc9u/Hb5bPHuKne5d2RRCOR4F1Nl7K/oG1x4gLpPpwBnWZCWZSNddYaxIWz/wg+GtHbXZxyWS8IVbVFyxYTMdFFf/A7b+5KbfonOtGdvDTbiQlTwX9OoSXoeRTmgOAeXJKm97aX6BTvLfGyOaNDiJ5+negcosVDrg/nzlQ0vRSrQ/iBeoKi0xEP4p8Is42wvJylxUVUK3TJBttnZpLeX4/tM/7zitxu634Iw49OXQFdllX/zcpbi7+01CLFtRQgOl++5qdV1apxobE5uZX2vTUev9xkzpURWe+TUt3TklxGzDOzueLvRSHh6Rm6wTG8rL6pPlNFSMiU/OpWWLJs2MZU6Cs54qtH9eFNVnKjj5LWlQUVbn+Ao/nWSSStQX+BnghRFqpT0PnMGnVZBqqR0RPRBt4V4qlwohgnVmKh22LD/IV2NvYDLucW+Yb3glZ/DPeyWRIGR4veoUXg6LLUuBT67wy5deY+Gg8m1Sx718cfD8PL7LR7toJe6+kKN/yIy3ed4iYWBXUHh/wzUp51hkTH4D1f81zawTHqBJ6yujzoKsmMiN4m8ekx+Y4CXPHA70vWEwuYKLkw7xjx7VrrBZFWuy6pTqVFdWGVo4oAC/+vXpdSQX7hdD5mOmqfg0zoR3HVt/4XOWiQsbpggI/9bP61bnuzLHflYGUUx8XAsFALYVzmVzWNw8Wc/9WWSi7kTKEw6cslGFB4nlRHakX4vBPQC4lYvq+rG6lQ6HcBq8mW2kSBvnEMUeddfSS6iJgLxE4ISPoJ0CqFFn1uYZ9kTllnIFolTfnFb0qrNDbN4gTtzXGz2MEsl8Nz7L0uGbFCF54Yz8p0BHGlcmEMDTfQEeqOslZxYP4UngGW0hAE2+vKJAiwiAEYXk1xae2CKOOmvuq8daPDn6W4NqevD8lqpNvIwZOXDA5D6/PZrviazCTKvHrr7xxKHiegJSpbtEwoScHqX2G5z6vQeFuON7pweq5BObnFsGFfx0dODgD7LhO26KQli2yOZIwoQv655Uk9GwNC0q35MuYiBZTiKHwJExsXTVKbgXLk5tSEO8uAN54yJEMT3jQTr1CJLRXYJ5sibjJYXyqJLgMsz+F+uXxSzF4Sy8Oxzt3vu7vTuG1jdS/iHK2XCCDRJqvwJX8BXAoLLJTqif/cYLVHDL6vJcTfDbT9S76FRYdkkgJyG6qgAqdTnmNj7JzD0u3XHO4cKlmkekfKDsTj3SK1O/j0CbIVwH9mhycfTMi2shnUoeqSurcDsBClFps+cnJnvp+eO7qTeNePTkS2saW+xlecg0ElK8V0GD/081vpRXbWz2t/0+PF7aD5mPYFLLEu7zhOEa2UJBBNBQXxESPpW2JpCk8UaJXRTC3JviGXvsOp9AieHmazgnNbKeDzTAlK9VhHJZKBS1hQgAAA=']

def render_top_navbar():
  st.markdown(EQ_STYLE, unsafe_allow_html=True)
  with st.container(key="equitas_nav"):
    cols = st.columns([1.5,1,1,1,1.2])
    with cols[0]:
      st.markdown('<div style="font:bold 24px Georgia;color:light-dark(#6843be,#a78bfa)">EQUITAS</div><div style="font-size:10px;color:light-dark(#52647b,#aab8cc)">EQUITY INTELLIGENCE PLATFORM</div>', unsafe_allow_html=True)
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
        <div style="padding-top:26px; font-size:0.88rem; color:light-dark(#52647b,#94a3b8);">
          Benchmark: <b style="color:light-dark(#14213a,#f8fafc);">{sec_sym}</b> &nbsp;•&nbsp; <span style="color:light-dark(#087f77,#2dd4bf);">{badge}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
  return resolved, sec_sym, cal_obj


def render_home_page():
  st.markdown('<style>\n.eqhero h1 a, .eqhero h1 [data-testid="stHeaderActionElements"],\n.eqhero [data-testid="stHeaderActionElements"] {display:none!important;}\n</style>', unsafe_allow_html=True)
  bench = fetch_benchmark_snapshot()
  n_val = bench["nifty"]["val"]
  n_chg = bench["nifty"]["chg"]
  s_val = bench["sensex"]["val"]
  s_chg = bench["sensex"]["chg"]

  n_cls = "index-pos" if n_chg >= 0 else "index-neg"
  s_cls = "index-pos" if s_chg >= 0 else "index-neg"
  n_arrow = "▲" if n_chg >= 0 else "▼"
  s_arrow = "▲" if s_chg >= 0 else "▼"

  st.markdown(f'<div class="eqhero"><div style="color:light-dark(#087f77,#2dd4bf);letter-spacing:2px;font-size:11px">EQUITY INTELLIGENCE PLATFORM</div><h1><span style="color:light-dark(#6843be,#a78bfa)">EQUI</span><span style="color:light-dark(#087f77,#2dd4bf)">TAS</span></h1><p class="eqtag">Understand. Analyse. Anticipate.</p><p>A unified analytical platform designed to explore Indian equities through financial statement analysis, market behaviour, quantitative modelling and forward looking risk assessment.</p><p>₹ Indian Equity Markets &nbsp; | &nbsp; Quantitative Research &nbsp; | &nbsp; Financial Intelligence</p><div class="eqmarket">NIFTY 50 &nbsp; {f"{n_val:,.2f}" if np.isfinite(n_val) else "Unavailable"} &nbsp; <span class="{n_cls}">{f"{n_arrow} {n_chg:+.2f}%" if np.isfinite(n_chg) else ""}</span><br>SENSEX &nbsp; {f"{s_val:,.2f}" if np.isfinite(s_val) else "Unavailable"} &nbsp; <span class="{s_cls}">{f"{s_arrow} {s_chg:+.2f}%" if np.isfinite(s_chg) else ""}</span></div></div>', unsafe_allow_html=True)
  st.markdown('<div class="eqsection">EXPLORE THE ANALYTICAL SUITE</div><div style="font:italic 14px Georgia;color:light-dark(#334155,#cbd5e1);line-height:1.65;margin:8px 0 16px">Three integrated environments. One comprehensive approach to equity research.</div>', unsafe_allow_html=True)

  c1, c2, c3 = st.columns(3)

  with c1, st.container(key="eqcard0"):
    st.markdown(
        f"""
        <div class="eqmodule"><span class="eqart"><img class="eqart-original" src="data:image/webp;base64,{EQ_ART[0]}" alt="Illustrative chart"></span>
          <div class="eqmodule-heading" style="display:flex; align-items:center; gap:12px;">
            <div style="background:rgba(45,212,191,0.16); border:1px solid rgba(45,212,191,0.4); border-radius:10px; padding:8px 11px; font-size:1.25rem;">📈</div>
            <div>
              <div class="mod-title">01. COMPANY INTELLIGENCE</div>
              <div class="mod-sub-teal">Complete Equity Research Workspace</div>
            </div>
          </div>
          <div class="mod-copy">
            Explore an individual company's complete financial profile, from real time price movements and valuation multiples to
            <b>dividend history, profitability</b>, financial statements, technical indicators and fundamental metrics.
          </div>
          <div class="eqfeatures">
            <div><span style="color:light-dark(#087f77,#2dd4bf);">✔</span> Real Time Price Analysis</div>
            <div><span style="color:light-dark(#087f77,#2dd4bf);">✔</span> Profit and Loss Statement</div>
            <div><span style="color:light-dark(#087f77,#2dd4bf);">✔</span> P/E and Valuation Analysis</div>
            <div><span style="color:light-dark(#087f77,#2dd4bf);">✔</span> Balance Sheet Analysis</div>
            <div><span style="color:light-dark(#087f77,#2dd4bf);">✔</span> Dividend History and Payout</div>
            <div><span style="color:light-dark(#087f77,#2dd4bf);">✔</span> Technical and Fundamental Indicators</div>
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
        <div class="eqmodule"><span class="eqart"><img class="eqart-original" src="data:image/webp;base64,{EQ_ART[1]}" alt="Illustrative chart"></span>
          <div class="eqmodule-heading" style="display:flex; align-items:center; gap:12px;">
            <div style="background:rgba(167,139,250,0.16); border:1px solid rgba(167,139,250,0.42); border-radius:10px; padding:8px 11px; font-size:1.25rem;">📉</div>
            <div>
              <div class="mod-title">02. MARKET REGIME ENGINE</div>
              <div class="mod-sub-purple">Quantitative Regime Intelligence</div>
            </div>
          </div>
          <div class="mod-copy">
            The regime switching analytical engine. Explore historical market movements, evaluate previous forecasts
            against actual outcomes and simulate future market behaviour under normal and stressed market conditions.
          </div>
          <div class="eqfeatures">
            <div><span style="color:light-dark(#6843be,#a78bfa);">✔</span> Real Time Market Movement</div>
            <div><span style="color:light-dark(#6843be,#a78bfa);">✔</span> Normal and Stress Regimes</div>
            <div><span style="color:light-dark(#6843be,#a78bfa);">✔</span> Historical Prediction Audit</div>
            <div><span style="color:light-dark(#6843be,#a78bfa);">✔</span> Macro and Commodity Signals</div>
            <div><span style="color:light-dark(#6843be,#a78bfa);">✔</span> Next Year Monte Carlo Forecast</div>
            <div><span style="color:light-dark(#6843be,#a78bfa);">✔</span> Technical Indicators and Live News</div>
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
        <div class="eqmodule"><span class="eqart"><img class="eqart-original" src="data:image/webp;base64,{EQ_ART[2]}" alt="Illustrative chart"></span>
          <div class="eqmodule-heading" style="display:flex; align-items:center; gap:12px;">
            <div style="background:rgba(245,158,11,0.16); border:1px solid rgba(245,158,11,0.4); border-radius:10px; padding:8px 11px; font-size:1.25rem;">⚖️</div>
            <div>
              <div class="mod-title">03. EQUITY COMPARATOR</div>
              <div class="mod-sub-amber">Comparative Equity Analytics</div>
            </div>
          </div>
          <div class="mod-copy">
            Evaluate two or more listed companies side by side through historical performance, prediction accuracy and forward
            looking simulations.
          </div>
          <div class="eqfeatures">
            <div><span style="color:light-dark(#925a07,#fbbf24);">✔</span> Multi Stock Comparison</div>
            <div><span style="color:light-dark(#925a07,#fbbf24);">✔</span> Prediction Accuracy</div>
            <div><span style="color:light-dark(#925a07,#fbbf24);">✔</span> Historical Performance</div>
            <div><span style="color:light-dark(#925a07,#fbbf24);">✔</span> Forward Forecasts</div>
            <div><span style="color:light-dark(#925a07,#fbbf24);">✔</span> Indexed Percentage Returns</div>
            <div><span style="color:light-dark(#925a07,#fbbf24);">✔</span> Comparative Analytical Insights</div>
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
        <div style="font-size:0.95rem; font-weight:800; color:light-dark(#14213a,#f8fafc); letter-spacing:0.03em; margin-bottom:12px;">
          THE THINKING BEHIND EQUITAS
        </div>
        <div style="display:flex; gap:24px; align-items:center; flex-wrap:wrap;">
          <div style="display:flex; gap:14px; align-items:center; min-width:270px;">
            {avatar_html}
            <div>
              <div style="font-size:1.1rem; font-weight:700; color:light-dark(#14213a,#f8fafc);">Drishti Poddar</div>
              <div style="font-style:italic; font-size:0.86rem; color:light-dark(#52647b,#94a3b8); line-height:1.7;">
                Undergraduate student pursuing a BBA in Finance and Marketing Analytics at Christ University, Bengaluru.
              </div>
            </div>
          </div>
          <div style="border-left:1px solid light-dark(rgba(71,85,105,0.308),rgba(148,163,184,0.22)); padding-left:20px; max-width:680px; color:light-dark(#334155,#cbd5e1); font-size:0.9rem; line-height:1.7;">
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
    stmt: pd.DataFrame, max_rows: int | None = None
) -> pd.DataFrame:
  if stmt is None or stmt.empty:
    return pd.DataFrame()
  df = stmt.copy()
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



PLOT_CONFIG = {"scrollZoom": True, "displayModeBar": True, "displaylogo": False,
               "doubleClick": "reset", "responsive": True}
PRICE_PERIODS = {"1D": "5d", "5D": "5d", "1M": "1mo", "3M": "3mo",
                 "6M": "6mo", "1Y": "1y", "3Y": "5y", "5Y": "5y", "MAX": "max"}
INTERVAL_NAMES = {"1 Minute": "1m", "5 Minutes": "5m", "15 Minutes": "15m",
                  "30 Minutes": "30m", "1 Hour": "60m", "Daily": "1d",
                  "Weekly": "1wk", "Monthly": "1mo"}


def _price_controls(prefix, default="5Y"):
  choices = list(PRICE_PERIODS) + ["Custom dates", "Specific day"]
  a, b = st.columns([1.7, 1])
  with a:
    view = st.selectbox("Price timeframe", choices, index=choices.index(default), key=prefix+"_period_v2")
  today = pd.Timestamp.now(tz="Asia/Kolkata").date()
  day = hours = None
  if view == "Specific day":
    default_day = (pd.Timestamp(today) - pd.offsets.BDay(1)).date() if today.weekday() >= 5 else today
    day = st.date_input("Trading date (IST)", value=default_day, min_value=today-timedelta(days=59), max_value=today, key=prefix+"_day")
    interval_opts = (["1 Minute"] if (today-day).days <= 6 else []) + ["5 Minutes", "15 Minutes", "30 Minutes", "1 Hour"]
    hours = st.slider("Trading hours (IST)", value=(clock_time(9,15),clock_time(15,30)), min_value=clock_time(9,15), max_value=clock_time(15,30), step=timedelta(minutes=5), format="HH:mm", key=prefix+"_hours")
  elif view == "Custom dates":
    start_default = (pd.Timestamp(today) - pd.DateOffset(years=5)).date()
    d1, d2 = st.columns(2)
    with d1:
      date_start = st.date_input("From date (IST)", value=start_default, min_value=datetime(1900,1,1).date(), max_value=today, key=prefix+"_start")
    with d2:
      date_end = st.date_input("Through date (IST)", value=today, min_value=datetime(1900,1,1).date(), max_value=today, key=prefix+"_end")
    day = (date_start, date_end)
    if date_start > date_end:
      st.warning("The start date must be on or before the end date.")
    interval_opts = ["Daily", "Weekly", "Monthly"]
  elif view in ("1D", "5D"):
    interval_opts = ["1 Minute", "5 Minutes", "15 Minutes", "30 Minutes", "1 Hour"]
  elif view == "1M":
    interval_opts = ["Daily", "15 Minutes", "30 Minutes", "1 Hour"]
  else:
    interval_opts = ["Daily", "Weekly", "Monthly"]
  with b:
    interval_label = st.selectbox("Price interval", interval_opts, key=prefix+"_interval_"+view+"_"+str(interval_opts[0]))
  return view, INTERVAL_NAMES[interval_label], day, hours


def _price_window(ticker, settings):
  view, interval, day, hours = settings
  if view == "Specific day":
    start = pd.Timestamp(day).tz_localize("Asia/Kolkata")
    end = start + pd.Timedelta(days=1)
    df = fetch_ohlcv_history(ticker, interval=interval, start=start, end=end)
    if not df.empty:
      df = df.between_time(hours[0], hours[1])
  elif view == "Custom dates":
    if day[0] > day[1]:
      return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])
    start = pd.Timestamp(day[0]).tz_localize("Asia/Kolkata")
    end = pd.Timestamp(day[1]).tz_localize("Asia/Kolkata") + pd.Timedelta(days=1)
    df = fetch_ohlcv_history(ticker, interval=interval, start=start, end=end)
  else:
    df = fetch_ohlcv_history(ticker, period=PRICE_PERIODS[view], interval=interval)
    if view == "1D" and not df.empty:
      df = df[df.index.date == df.index[-1].date()]
    elif view == "3Y" and not df.empty:
      df = df[df.index >= df.index[-1] - pd.DateOffset(years=3)]
  return df


def _time_chart(fig, settings=None, axis="xaxis", revision=None, lock_price_axis=True):
  """Use only the main chart; native Streamlit controls choose the data window.

  Bound the time axis to real observations so panning and zooming cannot
  introduce long blank spans. A fixed price axis prevents zooming one stock
  out of the chart when comparing equities with very different share prices.
  """
  interval = settings[1] if settings is not None else "1d"
  intraday = interval in {"1m", "5m", "15m", "30m", "60m"}
  # Remove controls inside the figure that can collide with its title or legend.
  fig.update_layout(dragmode="zoom", hovermode="x unified", uirevision=revision)
  fig.update_xaxes(type="date", fixedrange=False, rangeslider=dict(visible=False),
                   rangeselector=dict(visible=False),
                   hoverformat="%d %b %Y, %H:%M IST" if intraday else "%d %b %Y")
  fig.update_yaxes(fixedrange=lock_price_axis, autorange=True)
  dates = []
  for trace in fig.data:
    if getattr(trace, "x", None) is None:
      continue
    x = pd.to_datetime(trace.x, errors="coerce")
    x = pd.DatetimeIndex(x).dropna()
    if not x.empty:
      dates.extend([x.min(), x.max()])
  if dates:
    first, last = min(dates), max(dates)
    if first == last:
      half = pd.Timedelta(minutes=1) if intraday else pd.Timedelta(hours=12)
      first, last = first-half, last+half
    lo, hi = first.isoformat(), last.isoformat()
    fig.update_xaxes(range=[lo,hi], autorange=False)
    # Axis bounds are supported by modern Plotly. Keep older versions usable.
    try:
      fig.update_xaxes(minallowed=lo, maxallowed=hi,
                       autorangeoptions=dict(minallowed=lo, maxallowed=hi))
    except ValueError:
      pass
  if intraday:
    fig.update_xaxes(tickformatstops=[dict(dtickrange=[None, 86400000],value="%H:%M"),dict(dtickrange=[86400000,None],value="%d %b")])
  # The modebar stays above the plot. A horizontal legend has its own room.
  fig.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.02,
                               xanchor="left", x=0),
                    margin=dict(l=15,r=18,t=82,b=48))
  return fig


def _show_price_note(settings):
  st.caption("Yahoo Finance quoted prices in INR, without dividend adjustment or rebasing. Drag horizontally or scroll over the plot to zoom the time axis. Double click to reset. Select MAX for all available history, Custom dates for any historical window, or Specific day for recent intraday prices. Quotes may be delayed.")


def _full_table(data, hide_index=False, comparison=False, **kwargs):
  # HTML tables grow to fit all rows; wrapping avoids inner scrollbars.
  # The comparison table is transposed into groups of up to four stocks.
  df = data.data if hasattr(data, "data") and not isinstance(data, pd.DataFrame) else data
  df = pd.DataFrame(df).copy()
  if df.empty:
    st.info("No table data is available.")
    return
  if not hide_index:
    df = df.reset_index()
  groups = [df]
  if comparison and "Ticker" in df.columns:
    trans = df.set_index("Ticker").T
    groups = [trans.iloc[:,i:i+4].rename_axis("Metric").reset_index() for i in range(0,trans.shape[1],4)]
  elif len(df.columns) > 7:
    groups = [df[[df.columns[0],*df.columns[i:i+6]]].copy() for i in range(1,len(df.columns),6)]
  for frame in groups:
    def fmt(v):
      if pd.isna(v): return "Unavailable"
      if isinstance(v, (float, np.floating)): return f"{v:,.2f}"
      if isinstance(v, (int, np.integer)): return f"{v:,}"
      return str(v)
    cls = "eq-full-table eq-compare" if comparison else "eq-full-table"
    header = "".join(f"<th scope='col'>{escape(str(c))}</th>" for c in frame.columns)
    rows = []
    for row in frame.itertuples(index=False,name=None):
      cells = []
      for j,v in enumerate(row):
        if j == 0:
          cells.append(f"<th scope='row'>{escape(fmt(v))}</th>")
          continue
        style = "eq-num" if isinstance(v,(int,float,np.number)) else ""
        if pd.isna(v): style += " eq-muted"
        metric = str(row[0]) if comparison else str(frame.columns[j])
        if isinstance(v,(int,float,np.number)) and pd.notna(v) and any(q in metric for q in ("Return (%)", "Upside (%)", "Past Dev (%)", "YoY / QoQ (%)")):
          style += " eq-pos" if v >= 0 else " eq-neg"
        cells.append(f"<td class='{style}'>{escape(fmt(v))}</td>")
      rows.append("<tr>"+"".join(cells)+"</tr>")
    st.markdown(f"<table class='{cls}'><thead><tr>{header}</tr></thead><tbody>{''.join(rows)}</tbody></table>",unsafe_allow_html=True)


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

  if ohlcv_max.empty and clean_panel.empty:
    st.warning(f"Market history is unavailable for {ticker}. Please refresh or try another stock.")
    return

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
              <span>MCap: <b style="color:light-dark(#14213a,#f8fafc);">{_fmt_inr_cr(mkt_cap)}</b></span>
              <span>P/E: <b style="color:light-dark(#14213a,#f8fafc);">{_fmt_num(pe_trailing, 'x')}</b></span>
              <span>P/B: <b style="color:light-dark(#14213a,#f8fafc);">{_fmt_num(pb_ratio, 'x')}</b></span>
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
        <div style="font-size:0.76rem; color:light-dark(#52647b,#64748b);">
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
      _full_table(ov_meta, hide_index=True, use_container_width=True)

  # --- SECTION B: INTERACTIVE STOCK PERFORMANCE CHART ---
  st.markdown('<div id="sec-chart"></div>', unsafe_allow_html=True)
  st.markdown(
      """
      <div class="crw-sec-heading">Interactive Stock Price &amp; Performance Workspace</div>
      <div class="crw-sec-sub">Multi-timeframe Candlestick &amp; Line terminal with moving average overlays, volume bars, and return attribution</div>
      """,
      unsafe_allow_html=True,
  )

  ctrl_1, ctrl_4 = st.columns([1.2, 2.0])
  with ctrl_1:
    chart_type = st.radio("Chart Style", ["Candlestick", "Line"], horizontal=True, key="dd_chart_style_radio")
  with ctrl_4:
    ma_overlays = st.multiselect("Moving Averages (bars)", ["20 SMA", "50 SMA", "200 SMA"], default=["20 SMA", "50 SMA"], key="dd_chart_ma_sel")
  settings = _price_controls("dd_price")
  tf_choice = settings[0]
  bar_interval = next(label for label, code in INTERVAL_NAMES.items() if code == settings[1])
  _show_price_note(settings)
  chart_col, perf_col = st.columns([2.7, 1.0])
  df_view = _price_window(ticker, settings)
  if df_view.empty:
    with chart_col:
      st.warning(f"No quoted price data is available for {ticker} in this period. Try a trading day or a longer interval.")
  else:
    df_view = df_view.copy()
    for n in (20,50,200):
      df_view[f"MA{n}"] = df_view["Close"].rolling(n).mean()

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
                increasing_line_color="#15976d",
                decreasing_line_color="#d83c59",
                increasing_fillcolor="#15976d",
                decreasing_fillcolor="#d83c59",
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
                line=dict(color="#0d9488", width=2.3),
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
                    "<b>%{x|%d %b %Y %H:%M}</b><br>"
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
          "20 SMA": ("MA20", "#168bbd"),
          "50 SMA": ("MA50", "#9270e7"),
          "200 SMA": ("MA200", "#c78212"),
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

          font=dict(family="Inter, sans-serif", size=12),
          margin=dict(l=12, r=12, t=78, b=20),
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
          row=1,
          col=1,
      )
      main_fig.update_yaxes(
          title_text="Volume",
          row=2,
          col=1,
      )
      _time_chart(main_fig, settings, axis="xaxis2", revision=str((ticker,settings,chart_type)))
      st.plotly_chart(main_fig, use_container_width=True, theme="streamlit", config=PLOT_CONFIG)

    with perf_col:
      d_close = ohlcv_max["Close"] if not ohlcv_max.empty else pd.Series(dtype=float)

      def _calc_ret(n_bars: int) -> str:
        if len(d_close) > n_bars:
          r = (
              (spot / max(float(d_close.iloc[-1 - n_bars]), 1e-6)) - 1.0
          ) * 100.0
          c_hex = "light-dark(#08794f,#10b981)" if r >= 0 else "light-dark(#bd2346,#f43f5e)"
          return f"<span style='color:{c_hex}; font-weight:700;'>{r:+.2f}%</span>"
        return "<span style='color:light-dark(#52647b,#64748b);'>Unavailable</span>"

      ytd_mask = d_close[d_close.index.year == d_close.index[-1].year] if not d_close.empty else d_close
      if not ytd_mask.empty:
        ytd_r = ((spot / max(float(ytd_mask.iloc[0]), 1e-6)) - 1.0) * 100.0
        ytd_hex = "light-dark(#08794f,#10b981)" if ytd_r >= 0 else "light-dark(#bd2346,#f43f5e)"
        ytd_str = (
            f"<span style='color:{ytd_hex}; font-weight:700;'>{ytd_r:+.2f}%</span>"
        )
      else:
        ytd_str = "<span style='color:light-dark(#52647b,#64748b);'>Unavailable</span>"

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
      win_hex = "light-dark(#08794f,#10b981)" if win_ret >= 0 else "light-dark(#bd2346,#f43f5e)"

      st.markdown(
          f"""
          <div class="crw-perf-box">
            <div style="font-family:'Space Grotesk',sans-serif; font-weight:700; font-size:0.98rem; color:light-dark(#14213a,#f8fafc); margin-bottom:8px;">
              Performance Summary
            </div>
            <div class="crw-perf-row">
              <span style="color:light-dark(#52647b,#94a3b8);">Selected ({tf_choice}) Return</span>
              <span style="color:{win_hex}; font-weight:700;">{win_ret:+.2f}%</span>
            </div>
            <div class="crw-perf-row">
              <span style="color:light-dark(#52647b,#94a3b8);">1 Month Return</span>
              {_calc_ret(21)}
            </div>
            <div class="crw-perf-row">
              <span style="color:light-dark(#52647b,#94a3b8);">3 Month Return</span>
              {_calc_ret(63)}
            </div>
            <div class="crw-perf-row">
              <span style="color:light-dark(#52647b,#94a3b8);">6 Month Return</span>
              {_calc_ret(126)}
            </div>
            <div class="crw-perf-row">
              <span style="color:light-dark(#52647b,#94a3b8);">Year-to-Date (YTD)</span>
              {ytd_str}
            </div>
            <div class="crw-perf-row">
              <span style="color:light-dark(#52647b,#94a3b8);">1 Year Return</span>
              {_calc_ret(252)}
            </div>
            <div class="crw-perf-row">
              <span style="color:light-dark(#52647b,#94a3b8);">3 Year Return</span>
              {_calc_ret(756)}
            </div>
            <div style="margin-top:10px; padding-top:8px; border-top:1px dashed light-dark(rgba(71,85,105,0.07),rgba(148,163,184,0.09));">
              <div class="crw-perf-row">
                <span style="color:light-dark(#52647b,#94a3b8);">{tf_choice} Period High</span>
                <span style="color:light-dark(#14213a,#f8fafc); font-weight:600;">₹{win_high:,.2f}</span>
              </div>
              <div class="crw-perf-row">
                <span style="color:light-dark(#52647b,#94a3b8);">{tf_choice} Period Low</span>
                <span style="color:light-dark(#14213a,#f8fafc); font-weight:600;">₹{win_low:,.2f}</span>
              </div>
              <div class="crw-perf-row">
                <span style="color:light-dark(#52647b,#94a3b8);">Avg {bar_interval} Vol</span>
                <span style="color:light-dark(#334155,#cbd5e1); font-weight:600;">{avg_vol_win:,.0f}</span>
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
      <div class="crw-sec-sub">Income Statement, Balance Sheet &amp; Cash Flow Statement with period-over-period growth</div>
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
    st.caption("All available statement line items and reporting periods are displayed.")
  max_stmt_rows = None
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
        "color: #15976d; font-weight: 600;"
        if val >= 0
        else "color: #d83c59; font-weight: 600;"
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
      _full_table(styler, use_container_width=True, height=410)

  with tab_bs:
    bs_tbl = _build_formatted_statement_table(active_bs, max_rows=max_stmt_rows)
    if bs_tbl.empty:
      st.info(f"{fin_period} Balance Sheet data is unavailable for {ticker}.")
    else:
      styler = bs_tbl.style.format("{:,.2f}", na_rep="—")
      if "YoY / QoQ (%)" in bs_tbl.columns:
        styler = styler.map(_style_growth_col, subset=["YoY / QoQ (%)"])
      _full_table(styler, use_container_width=True, height=410)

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
      _full_table(styler, use_container_width=True, height=410)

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
    _full_table(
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
              line=dict(color="#9270e7", width=2.2),
              name="Implied P/E (Price / TTM EPS)",
          )
      )
      val_chart_fig.add_hline(
          y=med_pe_2y,
          line_dash="dash",
          line_color="#0d9488",
          annotation_text=f"2Y Median: {med_pe_2y:.1f}x",
      )
      val_chart_fig.update_layout(
          title="2-Year Implied P/E Multiple Trajectory",
          height=315,
          paper_bgcolor="rgba(0,0,0,0)",

          font=dict(family="Inter, sans-serif", size=11),
          margin=dict(l=10, r=10, t=38, b=10),
          yaxis_title="P/E Multiple (x)",
      )
      st.plotly_chart(val_chart_fig, use_container_width=True, theme="streamlit", config=PLOT_CONFIG)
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
      _full_table(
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
              marker_color="#168bbd",
          )
      )
      if ebitda_s is not None and not ebitda_s.empty:
        fig_growth.add_trace(
            go.Bar(
                x=[str(x)[:4] for x in ebitda_s.index],
                y=ebitda_s.values / 1e7,
                name="EBITDA (₹ Cr)",
                marker_color="#9270e7",
            )
        )
      if ni_s is not None and not ni_s.empty:
        fig_growth.add_trace(
            go.Bar(
                x=[str(x)[:4] for x in ni_s.index],
                y=ni_s.values / 1e7,
                name="Net Profit (₹ Cr)",
                marker_color="#15976d",
            )
        )
      fig_growth.update_layout(
          title="Annual Revenue, EBITDA & Net Profit (₹ Crores)",
          barmode="group",
          height=320,
          paper_bgcolor="rgba(0,0,0,0)",

          font=dict(family="Inter, sans-serif", size=11),
          margin=dict(l=10, r=10, t=38, b=10),
          legend=dict(orientation="h", y=1.02, x=0),
      )
      st.plotly_chart(fig_growth, use_container_width=True, theme="streamlit", config=PLOT_CONFIG)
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
                line=dict(color="#0d9488", width=2.2),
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
                line=dict(color="#9270e7", width=2.2),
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
                line=dict(color="#15976d", width=2.2),
                name="Net Profit Margin (%)",
            )
        )
      fig_margin.update_layout(
          title="Profitability Margin Trends (%)",
          height=320,
          paper_bgcolor="rgba(0,0,0,0)",

          font=dict(family="Inter, sans-serif", size=11),
          margin=dict(l=10, r=10, t=38, b=10),
          yaxis_title="Margin (%)",
          legend=dict(orientation="h", y=1.02, x=0),
      )
      st.plotly_chart(fig_margin, use_container_width=True, theme="streamlit", config=PLOT_CONFIG)
    else:
      st.info(
          f"Historical margin ratio trends are unavailable for {ticker}."
      )

  p_chart3, p_table_col = st.columns([1.15, 1.35])
  with p_chart3:
    if fcf_s is not None and not fcf_s.empty:
      fcf_yrs = [str(x)[:4] for x in fcf_s.index]
      fcf_vals = fcf_s.values / 1e7
      fcf_cols = ["#15976d" if v >= 0 else "#d83c59" for v in fcf_vals]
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

          font=dict(family="Inter, sans-serif", size=11),
          margin=dict(l=10, r=10, t=38, b=10),
          yaxis_title="₹ Crores",
      )
      st.plotly_chart(fig_fcf, use_container_width=True, theme="streamlit", config=PLOT_CONFIG)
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
    _full_table(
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
              marker_color="#0d9488",
              name="Annual Dividend / Share (₹)",
          )
      )
      fig_div.update_layout(
          title="Annual Cash Dividends Paid per Share (₹)",
          height=280,
          paper_bgcolor="rgba(0,0,0,0)",

          font=dict(family="Inter, sans-serif", size=11),
          margin=dict(l=10, r=10, t=38, b=10),
          yaxis_title="₹ / Share",
      )
      st.plotly_chart(fig_div, use_container_width=True, theme="streamlit", config=PLOT_CONFIG)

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
      _full_table(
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
            line=dict(color="#7486a5", width=2.0),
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
        "20 SMA": ("SMA20", "#0d9488"),
        "50 SMA": ("SMA50", "#9270e7"),
        "100 SMA": ("SMA100", "#168bbd"),
        "200 SMA": ("SMA200", "#c78212"),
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
              line=dict(color="#9270e7", width=1.8),
              name="RSI (14)",
          ),
          row=2,
          col=1,
      )
      tech_fig.add_hline(
          y=70, line_dash="dash", line_color="#d83c59", row=2, col=1
      )
      tech_fig.add_hline(
          y=30, line_dash="dash", line_color="#15976d", row=2, col=1
      )
      tech_fig.update_yaxes(title_text="RSI", range=[0, 100], row=2, col=1)
    else:
      hist_colors = [
          "#15976d" if v >= 0 else "#d83c59"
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
              line=dict(color="#0d9488", width=1.5),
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
              line=dict(color="#c78212", width=1.3),
              name="Signal",
          ),
          row=2,
          col=1,
      )
      tech_fig.update_yaxes(title_text="MACD", row=2, col=1)

    tech_fig.update_layout(
        height=440,
        paper_bgcolor="rgba(0,0,0,0)",

        font=dict(family="Inter, sans-serif", size=11),
        margin=dict(l=12, r=12, t=24, b=12),
        hovermode="x unified",
        legend=dict(orientation="h", y=1.02, x=0),
    )
    tech_fig.update_yaxes(
        title_text="Price (₹)", row=1, col=1
    )
    st.plotly_chart(tech_fig, use_container_width=True, theme="streamlit", config=PLOT_CONFIG)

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
            "light-dark(#08794f,#10b981)"
            if sc > 0.1
            else ("light-dark(#bd2346,#f43f5e)" if sc < -0.1 else "light-dark(#52647b,#94a3b8)")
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
              <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:5px; font-size:0.75rem; color:light-dark(#52647b,#94a3b8);">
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
      _full_table(cal_events_df, hide_index=True, use_container_width=True)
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
  if clean.empty:
    st.warning("Stock or benchmark history is unavailable. The regime model cannot run without genuine market observations.")
    return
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
          "Historical Share Prices",
          "2025 Prediction vs. 2026 Reality",
          "Present vs. Next Year",
      ],
      horizontal=True,
      key="og_mode_radio",
  )

  fig = go.Figure()
  if mode_choice == "Historical Share Prices":
    settings = _price_controls("og_price")
    _show_price_note(settings)
    actual = _price_window(ticker, settings)
    if actual.empty:
      st.warning("Quoted data is unavailable for the selected period.")
    else:
      fig.add_trace(go.Scatter(x=actual.index, y=actual["Close"], mode="lines" if len(actual)>1 else "markers", line=dict(color="#0d9488", width=2.4), name=f"{ticker} Actual", hovertemplate="₹%{y:,.2f}<extra>%{fullData.name}</extra>"))
    st.markdown(f"#### {ticker} | Actual quoted share price (₹)")
    _time_chart(fig, settings, revision=str((ticker,settings)))
  elif mode_choice == "2025 Prediction vs. 2026 Reality":
    audit = compute_past_2025_to_2026_audit(clean, cal, spot)
    actual_post = clean[clean.index >= "2025-11-01"]["stock"]
    fig.add_trace(
        go.Scatter(
            x=actual_post.index,
            y=actual_post.values,
            mode="lines",
            line=dict(color="#15976d", width=2.5),
            name="Historical adjusted close (model audit)",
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
              line=dict(color="#9270e7", width=2.2, dash="dash"),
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
    st.markdown(f"#### {ticker} | Dec 2025 Regime Forecast vs. Realized Trajectory")
  else:
    hist_tail = clean["stock"].tail(126).copy()
    hist_tail.iloc[-1] = spot
    fwd_dates = pd.bdate_range(start=hist_tail.index[-1], periods=len(p50))
    fig.add_trace(
        go.Scatter(
            x=hist_tail.index,
            y=hist_tail.values,
            mode="lines",
            line=dict(color="#168bbd", width=2.2),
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
            line=dict(color="#0d9488", width=2.5),
            name="Median Regime Forecast",
        )
    )
    st.markdown(f"#### {ticker} | {horizon_days} Trading Day Regime Forecast")

  fig.update_layout(
      height=430,
      paper_bgcolor="rgba(0,0,0,0)",

      margin=dict(l=12, r=12, t=82 if mode_choice == "Historical Share Prices" else 58, b=48),
      hovermode="x unified",
  )
  fig.update_yaxes(title_text="Price (₹)")
  if mode_choice != "Historical Share Prices":
    _time_chart(fig, revision=str((ticker, mode_choice, horizon_days)))
  st.plotly_chart(fig, use_container_width=True, theme="streamlit", config=PLOT_CONFIG)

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
            f"<div class='news-pill'><b>[{h['score']:+.2f}]</b> {h['title']} <span style='color:light-dark(#52647b,#94a3b8); font-size:0.8rem;'>({h['source']})</span></div>",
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
  st.markdown("""<div class="page-header eq-comparison-header"><div class="page-header-title">Comparative Analytics | Equity Comparator</div><div class="page-header-sub">Compare actual quoted share prices, historical model audits and forward regime simulations.</div></div>""", unsafe_allow_html=True)
  default_basket = [t for t in ["DRREDDY.NS", "SUNPHARMA.NS", "TCS.NS", "HDFCBANK.NS"] if t in available_tickers]
  c1,c2,c3 = st.columns([2.4,1.0,1.0])
  with c1:
    selected_basket = st.multiselect("Select 2 or more NSE stocks to compare", available_tickers, default=default_basket[:3], key="comp_basket_ms")
  with c2:
    comp_horizon = st.selectbox("Forecast Horizon (trading days)", [63,126,252], index=2, key="comp_horizon_sel")
  with c3:
    st.markdown("<div style='height:26px'></div>",unsafe_allow_html=True)
    run_btn = st.button("Run Comparative Engine", type="primary", use_container_width=True,key="comp_run_btn")
  if len(selected_basket)<2:
    st.warning("Select at least 2 stocks to compare.")
    return
  if run_btn:
    st.cache_data.clear()
  signature = (tuple(selected_basket),int(comp_horizon))
  if run_btn or st.session_state.comp_result is None or st.session_state.get("comp_result_signature") != signature:
    with st.spinner("Running multi-stock regime simulations..."):
      st.session_state.comp_result = run_comparative_analysis(selected_basket,trained_tickers,fetch_live_macro_signals(),horizon_days=int(comp_horizon),paths_count=1200)
      st.session_state.comp_result_signature = signature
  res = st.session_state.comp_result
  comp_df = res["table"].copy()
  series_map = res["series"]
  if res.get("missing"):
    st.warning("Model metrics unavailable due to missing stock or benchmark history: "+", ".join(res["missing"]))
  st.markdown("### Comparative metrics")
  st.caption("Every metric is visible. Stocks appear in columns, with additional groups below for larger baskets. Price return uses quoted closing prices; volatility and audit statistics use the existing adjusted historical model series. Forecasts are estimates.")
  if not comp_df.empty:
    _full_table(comp_df, hide_index=True, comparison=True)
    st.download_button("Download complete comparison CSV", data=comp_df.to_csv(index=False).encode("utf-8-sig"), file_name="equitas_comparison.csv", mime="text/csv", key="comp_csv")
  else:
    st.info("No comparison model metrics are available. The quoted price chart can still be used below.")
  tab_hist,tab_fwd = st.tabs(["Actual Share Prices (₹)","Forward Regime Projection (₹)"])
  palette = ["#0d9488", "#9270e7", "#c78212", "#168bbd", "#15976d", "#d83c59"]
  with tab_hist:
    settings = _price_controls("comp_price")
    if st.button("Refresh quoted prices",key="comp_refresh_quotes"):
      fetch_ohlcv_history.clear()
    _show_price_note(settings)
    fig_h = go.Figure()
    missing = []
    timestamps = []
    for i,sym in enumerate(selected_basket):
      history = _price_window(sym,settings)
      if history.empty:
        missing.append(sym)
        continue
      date_format = "%d %b %Y %H:%M" if settings[1] not in {"1d","1wk","1mo"} else "%d %b %Y"
      timestamps.append(f"{sym}: {history.index[0].strftime(date_format)} to {history.index[-1].strftime(date_format)}")
      fig_h.add_trace(go.Scatter(x=history.index,y=history["Close"],mode="lines" if len(history)>1 else "markers",connectgaps=False,line=dict(color=palette[i%len(palette)],width=2.2),name=sym,hovertemplate="₹%{y:,.2f}<extra>%{fullData.name}</extra>"))
    if missing:
      st.warning("No quoted data for this selection: "+", ".join(missing))
    if fig_h.data:
      st.markdown("#### Actual quoted share prices (₹)")
      fig_h.update_layout(height=510,paper_bgcolor="rgba(0,0,0,0)")
      fig_h.update_yaxes(title_text="Share price (₹)",tickprefix="₹",tickformat=",.2f")
      _time_chart(fig_h,settings,revision=str((tuple(selected_basket),settings)))
      st.plotly_chart(fig_h,use_container_width=True,theme="streamlit",config=PLOT_CONFIG)
      st.caption("Available data coverage (IST): "+" | ".join(timestamps))
    else:
      st.info("No prices are available for this period. Select another trading date or interval.")
  with tab_fwd:
    st.caption("Model estimates, not actual future prices. Each forecast starts from that stock's own quote in rupees.")
    fig_f = go.Figure()
    for i,(sym,obj) in enumerate(series_map.items()):
      fig_f.add_trace(go.Scatter(x=obj["fwd_dates"],y=obj["fwd_p50"],mode="lines",line=dict(color=palette[i%len(palette)],width=2.3),name=f"{sym} Median",hovertemplate="₹%{y:,.2f}<extra>%{fullData.name}</extra>"))
    if fig_f.data:
      st.markdown(f"#### {comp_horizon} trading day median regime forecast (₹)")
      fig_f.update_layout(height=480,paper_bgcolor="rgba(0,0,0,0)")
      _time_chart(fig_f, revision=str((tuple(selected_basket),comp_horizon,"forecast")))
      fig_f.update_yaxes(title_text="Projected share price (₹)",tickprefix="₹")
      st.plotly_chart(fig_f,use_container_width=True,theme="streamlit",config=PLOT_CONFIG)
    else:
      st.info("Forecast data is unavailable.")
  st.markdown('<div class="footer-bar">EQUITAS &nbsp;|&nbsp; EQUITY INTELLIGENCE PLATFORM &nbsp;|&nbsp; Understand. Analyse. Anticipate. &nbsp;•&nbsp; Created by Drishti Poddar.</div>',unsafe_allow_html=True)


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
