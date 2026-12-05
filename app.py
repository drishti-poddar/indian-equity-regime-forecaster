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
