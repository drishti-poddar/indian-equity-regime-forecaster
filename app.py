import time
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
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
    page_title="Live Quant Regime Forecaster",
    layout="wide",
)

SECTOR_MAP = {
    "TCS.NS": "^CNXIT",
    "INFY.NS": "^CNXIT",
    "WIPRO.NS": "^CNXIT",
    "SUNPHARMA.NS": "^CNXPHARMA",
    "M&M.NS": "^CNXAUTO",
    "HDFCBANK.NS": "^NSEBANK",
    "RELIANCE.NS": "^NSEI",
}


def simulate_regime_switching_sector_paths(
    s0: float,
    sector_paths: np.ndarray,
    sector_beta: float,
    normal_mu: float,
    normal_vol: float,
    stress_mu: float,
    stress_vol: float,
    stress_prob_init: float = 0.20,
    p_stay_normal: float = 0.97,
    p_stay_stress: float = 0.90,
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


def fetch_live_spot(ticker: str, fallback: float) -> float:
  try:
    info = yf.Ticker(ticker).fast_info
    price = info.get("lastPrice") or info.get("regularMarketPrice")
    if price is not None and float(price) > 0:
      return float(price)
  except Exception:
    pass
  return fallback


st.sidebar.header("Model & Stream Settings")
selected_ticker = st.sidebar.selectbox(
    "Select Equity Ticker", list(SECTOR_MAP.keys()), index=0
)
custom_ticker = st.sidebar.text_input("Or Enter Custom NSE Ticker", "")
ticker = (
    custom_ticker.strip().upper() if custom_ticker.strip() else selected_ticker
)
sector = SECTOR_MAP.get(ticker, "^NSEI")

refresh_sec = st.sidebar.slider("Live Poll Interval (seconds)", 5, 60, 15)
forecast_days = st.sidebar.slider(
    "Forecast Horizon (Trading Days)", 30, 252, 252
)
n_paths = st.sidebar.selectbox("Monte Carlo Paths", [1000, 2000, 3000], index=1)

st.sidebar.subheader("Regime Parameters")
normal_mu = st.sidebar.slider(
    "Normal Regime Drift (mu)", -0.10, 0.25, 0.11, 0.01
)
stress_mu = st.sidebar.slider(
    "Stress Regime Drift (mu)", -0.40, 0.00, -0.12, 0.01
)
stress_vol_mult = st.sidebar.slider(
    "Stress Volatility Multiplier", 1.1, 2.0, 1.35, 0.05
)

st.title("Real-Time Regime-Switching & Sector Quant Forecaster")
st.caption(
    f"Live Stochastic Workbench | Equity: **{ticker}** | Benchmark:"
    f" **{sector}**"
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
  stress_prob_init = float(
      np.clip(0.15 + max(vol_ratio - 1.0, 0.0) * 0.8, 0.15, 0.85)
  )

  cov = np.cov(clean["stock_ret"], clean["sec_ret"])
  sector_beta = float(cov[0, 1] / cov[1, 1])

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
      normal_mu=normal_mu,
      normal_vol=vol_1y * 0.85,
      stress_mu=stress_mu,
      stress_vol=max(vol_1y * stress_vol_mult, vol_10d * 1.15),
      stress_prob_init=stress_prob_init,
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

  c1, c2, c3, c4, c5 = st.columns(5)
  c1.metric("Live Spot Price", f"₹{spot:,.2f}", f"{spot_delta:+.2f}")
  c2.metric(
      f"{forecast_days}d Median Target", f"₹{med_end:,.2f}", f"{med_delta:+.2f}"
  )
  c3.markdown(
      f"""
      <div style="line-height:1.25;">
        <div style="font-size:0.85rem; color:#9ca3af;">80% Range (10th–90th)</div>
        <div style="font-size:1.25rem; font-weight:600; margin-top:4px;">
          ₹{p10[-1]:,.0f} – ₹{p90[-1]:,.0f}
        </div>
      </div>
      """,
      unsafe_allow_html=True,
  )
  c4.metric(
      "10D / 1Y Vol Ratio", f"{vol_ratio:.2f}x", f"1Y Vol: {vol_1y:.1%}"
  )
  c5.metric(
      "Reactive Stress Weight",
      f"{stress_prob_init:.1%}",
      f"Sector Beta: {sector_beta:.2f}",
  )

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
      height=460,
      margin=dict(l=20, r=20, t=35, b=20),
      xaxis_title="Trading Days Ahead",
      yaxis_title="Projected Share Price (₹)",
      hovermode="x unified",
  )
  st.plotly_chart(fig, width="stretch")
  st.caption(
      f"Last synced & simulated at {time.strftime('%Y-%m-%d %H:%M:%S')}"
      f" (auto-refreshing every {refresh_sec}s)"
  )


live_forecast_panel()
