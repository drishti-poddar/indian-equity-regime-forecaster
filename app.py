def run_comparative_analysis(
    tickers: list[str],
    trained_tickers: dict,
    macro: dict,
    horizon_days: int = 252,
    paths_count: int = 1200,
) -> dict:
  """Runs on-demand comparative analytics with full time-series for Real Time, Predictions, and Forecast."""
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

    # Past (Dec 2025 -> Present) Prediction Audit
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

    # Forward Next-Year Forecast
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


def render_comparative_analysis_view():
  st.subheader("On-Demand Comparative Analysis (2–3 Companies)")
  st.caption(
      "Runs only when you click **Run Comparison**. Switch between **Real Time Analysis**, **Predictions**, and **Forecast** below."
  )

  if "comp_tab" not in st.session_state:
    st.session_state.comp_tab = "Real Time Analysis"

  default_peers = [t for t in available_tickers if t != ticker][:2]
  chosen = st.multiselect(
      "Select 2 or 3 Equities",
      available_tickers,
      default=[ticker] + default_peers[:2],
      max_selections=3,
  )
  extra_comp = (
      st.text_input(
          "Optional Extra Ticker (adds a 3rd if only 2 are selected)", ""
      )
      .strip()
      .upper()
  )

  final_list = list(dict.fromkeys(chosen))
  if extra_comp and extra_comp not in final_list and len(final_list) < 3:
    final_list.append(extra_comp)

  if st.button("Run Comparison", type="primary"):
    if len(final_list) < 2:
      st.warning("Please select at least 2 companies to compare.")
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
        "Pick 2 or 3 companies above and click **Run Comparison** to populate the 3 tabs."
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
  palette = ["#38bdf8", "#a78bfa", "#34d399"]
  fill_palette = [
      "rgba(56, 189, 248, 0.14)",
      "rgba(167, 139, 250, 0.14)",
      "rgba(52, 211, 153, 0.14)",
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
          s_data["spot"] if use_actual_inr else float(s_data["indexed_1y"].iloc[-1])
      )
      lbl_suffix = f"₹{s_data['spot']:,.2f}" if use_actual_inr else f"{spot_y:.1f}"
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

  else:  # Forecast
    f_fig = go.Figure()
    for idx, (sym, s_data) in enumerate(series_store.items()):
      col = palette[idx % len(palette)]
      f_col = fill_palette[idx % len(fill_palette)]
      spot_v = max(float(s_data["spot"]), 1e-6)
      rec_s = s_data["actual_1y"].tail(45)

      rec_y = rec_s.values if use_actual_inr else (rec_s.values / spot_v) * 100.0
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
