# EQUITAS V3
**Indian equity research, made clear.**  
Created by Drishti Poddar, Christ University, Bengaluru.

## 1. Start here

This is a complete replacement project, not a CSS patch. The release includes a real trained V3 snapshot, a preserved V2 fallback, the complete Python training pipeline, and a Colab notebook. No accounts, API keys, or Globe image are required.

### Preview locally before replacing GitHub

1. Extract the release ZIP.
2. Open the extracted EQUITAS_V3 directory in a terminal.
3. Use Python 3.12. Install dependencies with `python -m pip install -r requirements.txt`.
4. Run `python -m streamlit run app.py`.
5. Check Market, Company, Forecasts, Compare and Portfolio.
6. Back up your existing deployment or create a new branch before replacing it. No existing repository was modified by this delivery.

### Deploy on Streamlit Community Cloud

In your GitHub repository, upload **the contents** of this project directory at the same level as the existing app.py (including the data and .streamlit folders). Keep your existing repository's branch and app entry path unless you deliberately change them. Use the new requirements.txt. Reboot the app after the updated files are committed, then check the Forecasts page for the version and snapshot date. Do not upload raw cache files or temporary logs. The included V3 artifact is readable immediately; no need to run Colab just to preview.

If the current entry file is not app.py, either adjust the deployment's entry point or rename the new app file accordingly. Existing branding assets, old charts, and calibrated_params.json are not required by this replacement. Do not delete your old revision until the new one is working. The new version reads data/forecast_v3.json, not the legacy calibrated_params.json.

## 2. The redesigned user journey

1. **Market:** first see actual market observations, open major modules with visible buttons, explore sector returns or macro indicators, or run a configurable screener.
2. **Company:** select an NSE company without using a sidebar. Research actual prices, fundamentals and technical indicators; view full annual/quarterly statements and dividends; explore market multiples and editable intrinsic valuation; see sourced news.
3. **Forecasts:** select a company and time horizon, view endpoint estimates and calibrated uncertainty, compare with the unchanged-price benchmark, or open the separate economic scenario and model evidence views.
4. **Compare:** choose two to eight stocks (including custom NSE tickers); actual rupee prices are the default. Indexed returns are optional and start on a common observed date. Compare financial ratios and dated forecast results.
5. **Portfolio:** specify stocks and allocation weights; understand historical performance, drawdown, historical loss quantile, Sharpe, Sortino and correlation. This is a hypothetical daily-rebalanced portfolio, not an account or a trade execution tool.

All five workspaces are in the full-width top navigation. Stock selectors appear where needed. Statement tables are static rather than tiny scroll boxes. Charts support pan/zoom inside the chart, and no duplicate range-slider chart is shown. The stock period chooser fetches real intraday bars for short periods and daily history for long periods. The history available for a given exchange/ticker/interval is limited by the provider. Historical and intraday quotes may be delayed. No normalization occurs unless the user explicitly chooses indexed returns.

White-only presentation uses a restrained paper-white, forest ink, muted brass and warm gray visual palette; Georgia headlines and clean native controls. No globe, gradients, dark mode toggle, dense card grids or decorative stock images.

## 3. Forecast training

The supplied training run uses real downloaded price/history data (not test fixtures), and the exact metrics are in TRAINING_RESULTS.md and data/forecast_validation_summary.csv. The program can be rerun from Colab or a local terminal.

### Google Colab

1. Open Google Colab and upload EQUITAS_train_V3.ipynb from the project.
2. Run its cells in order. When requested, upload the full EQUITAS_V3.zip release. Optional historical publication-dated CSVs are explained below.
3. Run the training cell. The notebook runs the same train.py as the project; wait for its progress and metrics. The provider may rate-limit requests. If some stock combinations fail, run the resume cell. It retries missing combinations, reuses daily download cache and keeps prior results.
4. Download the results ZIP. Inspect the validation summary and training failure list. Update your repository's **data/forecast_v3.json** and the matching five CSVs together only after reviewing the results. V2 fallback remains separate. Your existing website does not train models when users open it.

### Local optional retraining

```sh
python train.py --out training_output
python train.py --out training_output --resume
```

To evaluate two stocks quickly:
```sh
python train.py --symbols TCS.NS INFY.NS --horizons 1 5 21 --out sample_training
```

Use a new output directory for a new dated full evaluation. Resume is for filling missing combinations under the same settings, not refreshing all previously trained snapshots. It may mix snapshot dates when resumed across days; every forecast has its own origin. Only copy outputs after successful validation. If no forecasts are available the trainer exits with a nonzero status. No previous deployed artifacts are altered automatically.

## 4. Forecasting methodology and input inventory

The model predicts the log change in the split-adjusted, dividend-excluded closing price over 1, 5, 21, 63, 126 and 252 trading sessions. It estimates the endpoint price only; it does not pretend there is a known daily path.

* Baseline: unchanged origin price. Candidates: conservative historical trend, Ridge regression and regularised histogram gradient boosting. Validation requires a candidate to improve the baseline by 2% before choosing complexity. A pre-test choice is retained even if later testing is disappointing; the app labels those forecasts experimental and shows the benchmark.
* Daily technical features: returns over several windows, rolling and EWMA volatility, drawdowns, momentum, moving-average deviation, RSI, volume shocks, OHLC range and overnight gap, relative returns and market/sector beta. A rolling volatility-state ratio represents changing market risk without relying on future labels.
* Historical market and macro inputs: Nifty 50, India VIX, stock's mapped sector index, USD/INR, Brent and WTI oil, gold, copper, US 10-year yield, Dollar Index, S&P 500, Nasdaq, Nikkei, Hang Seng and Nifty financial services. Domestic indices may share the equity's date; foreign/commodity/currency series are lagged to strictly earlier dates. Availability is captured from the actual provider and can differ by stock and period. Sector mapping comes from the prior calibrated universe; broad-market mapping is used when there is no specific mapping.
* Financial statements, live earnings ratios, headlines and dividends are available in research but **current data is NOT inserted into historical training.** Doing that creates look-ahead bias. Reliable historical as-published macro releases, earnings, filings, management guidance, news sentiment, FII/DII flows, order-book signals, RBI decisions, competitive events and corporate actions need timestamped histories; these are not all included by default. The optional CSV mechanism can add numeric observations when such data is available, legally usable and audited.
* Optional CSV columns: `ticker,available_at,eps_growth,earnings_surprise,news_sentiment,repo_rate,fii_net_flow,...` with numeric variables and UTC/ISO publication timestamps. Use the stock ticker or ALL for market-wide entries. Use **actual publication time**, not the period end date. Sort and avoid duplicate publication days; the importer keeps the last nonmissing value per variable and scope for duplicate dates. Features are lagged by a calendar day and expire after 120 days. Missing variables remain missing and their selection coverage is reported. Point-in-time news must be validated separately.
* Split chronology: earliest history trains, two expanding validation folds choose the candidate, separate calibration estimates the 50% and 80% ranges, and a later test scores forecasts. The train labels used at each cut must end before the query date, with label purging between stages. Features are selected for availability using initial train data only. At serving snapshot the chosen model is refit on all realized labels after scores have been fixed.
* Range estimation: absolute residual radii scaled by EWMA volatility, quantile-calibrated on pre-test observations. Actual coverage and interval width/score are reported; correlated time-series errors undermine any exact conformal guarantee. Longer horizons have overlapping evaluations and often few independent windows.
* Accuracy: report MAPE on prices, MAE/RMSE in INR, direction accuracy where defined, empirical coverage, model selection error, number of origins and nonoverlapping windows. Test evidence is retrospective and overlaps previously examined market history. This is not a fresh prospective holdout or guarantee that V3 beats V2 or a baseline. Record forecasts prospectively from this release onward before drawing new conclusions.
* Missing data: no fabricated bars or mislabeled live forecasts. Historical offline V2 forecasts are visibly dated and used only for stock/horizon combinations missing from V3. Live quotes, financial ratios and history have no synthetic fallback.
* Scenario regression: a mathematically separate one-session association model, not a causal forecast and not added to the trained endpoint price. Valuation: editable DCF for non-financials and dividend model for banks; when provider inputs are incomplete, users must verify/enter them.

For more background:
* yfinance download API: https://ranaroussi.github.io/yfinance/reference/api/yfinance.download.html
* scikit-learn temporal splitting: https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html
* Streamlit caching: https://docs.streamlit.io/develop/api-reference/caching-and-state/st.cache_data

## 5. What is intentionally removed or consolidated

The previous app had overlapping legacy Monte Carlo/regime tools, separate forecast audit/workspace, strategy lab, risk lab, watchlist, AI, reports, and macro pages, with many controls that could be overlooked. Separate strategy trading simulations, AI chatbot, accounts, custom scroll effects, watchlist persistence and legacy manually weighted drift simulation have been removed rather than duplicating the experience or implying trading recommendations. Risk and macro functions move to Portfolio, Market and Forecasts. Research exports are visible on relevant sections (CSV and Markdown research note); automated PDF and live broker execution are not included. The independent test evidence remains visible in Forecasts.

## 6. Files

* app.py: complete new Streamlit interface
* market_data.py: price, statement, news and data adapter
* forecast_engine.py: feature engineering, selection, calibration and evaluation
* train.py: real data downloader, resume and export
* EQUITAS_train_V3.ipynb: ready-to-run Colab notebook
* requirements.txt and .streamlit/config.toml: environment and white theme
* data/universe.json: 82-stock universe with prior sector mappings
* data/market_snapshot.csv: genuine dated market observations from the training download, for instant home rendering; refresh for latest quotes
* data/forecast_v3.json: real V3 forecast snapshot, subject to coverage and validation
* data/forecast_v2.json: real previously completed fallback snapshot
* data/*.csv: matching V3 evaluation, failures, features and backtest origin details
* tests/: offline deterministic engine/UI smoke tests
* TRAINING_RESULTS.md: exact released model results
* WORKFLOW_AUDIT.md: design decisions and gaps

### Tests

```sh
python -m unittest discover -s tests -v
```

Tests use explicitly synthetic fixtures ONLY in a test process. The production application never uses fixture data. The package is a research tool, not financial advice, a live exchange feed, or a promise of returns.
