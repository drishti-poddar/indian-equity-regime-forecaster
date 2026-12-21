# V3 training results · actual historical market data

Generated: 2026-12-18T22:42:24.451966+00:00 UTC (each record includes its own snapshot date).
Stock universe: 82 of 82. Trained: 478 of 492 requested combinations. Latest close in these records: 2026-12-17.
Available factor series: 20 of 20. Missing: None at download level. Individual feature availability varies and is shown in feature_coverage.csv.
Historical publication-dated external fundamentals/news supplied: False.

## Retrospective results (mean per stock and horizon combination)

| Trading sessions | Combinations | V3 price error % | Unchanged price error % | 80% coverage % | Median nonoverlapping windows |
|---:|---:|---:|---:|---:|---:|
| 1 | 82 | 1.29 | 1.29 | 79.79 | 374 |
| 5 | 82 | 2.99 | 2.99 | 79.76 | 125 |
| 21 | 82 | 6.46 | 6.28 | 78.95 | 30 |
| 63 | 82 | 11.80 | 10.77 | 80.87 | 10 |
| 126 | 79 | 17.53 | 15.09 | 75.22 | 5 |
| 252 | 71 | 25.33 | 21.20 | 68.79 | 3 |

Overall V3 mean error: **10.53%** versus baseline **9.30%**. Mean observed 80% coverage: **77.43%**. Baseline comparison: 21 wins, 341 ties, 116 losses.

Earlier V2: 477 evaluated stock/horizon combinations, mean model error 9.42%, baseline 8.78%, 80% interval coverage 70.09%. **Do not directly compare these as identical tests:** training splits, dates and samples differ. V3 is not proven more accurate. In particular its aggregate point estimates did not beat the unchanged-price benchmark. V3 range coverage is closer to its 80% target on its retrospective evaluation, but coverage is not guaranteed and long-horizon bands still under-cover.

## Model choices

| Selected model | Combinations |
|---|---:|
| Unchanged price | 341 |
| Gradient boosting | 66 |
| Shrunk trend | 49 |
| Ridge | 22 |

## Excluded periods

All 82 stocks have at least one V3 record. 14 requested combinations could not satisfy the minimum training/selection/calibration/test history requirements.
V2 may supply a clearly dated fallback for excluded V3 combinations if available. No forecast is invented.

| Stock | Trading sessions | Reason |
|---|---:|---|
| LEMONTREE.NS | 252 | ValueError: insufficient purged selection/calibration/test observations |
| IRCTC.NS | 126 | ValueError: insufficient purged selection/calibration/test observations |
| IRCTC.NS | 252 | ValueError: insufficient usable history after horizon purge |
| AUBANK.NS | 252 | ValueError: insufficient purged selection/calibration/test observations |
| BSE.NS | 252 | ValueError: insufficient purged selection/calibration/test observations |
| ANGELONE.NS | 126 | ValueError: insufficient initial training observations |
| ANGELONE.NS | 252 | ValueError: insufficient usable history after horizon purge |
| HAL.NS | 252 | ValueError: insufficient purged selection/calibration/test observations |
| ADANIGREEN.NS | 252 | ValueError: insufficient purged selection/calibration/test observations |
| ALKEM.NS | 252 | ValueError: insufficient purged selection/calibration/test observations |
| MAXHEALTH.NS | 126 | ValueError: insufficient initial training observations |
| MAXHEALTH.NS | 252 | ValueError: insufficient usable history after horizon purge |
| DMART.NS | 252 | ValueError: insufficient purged selection/calibration/test observations |
| VBL.NS | 252 | ValueError: insufficient purged selection/calibration/test observations |

## Interpretation and next investigation

Complex models did not consistently add predictive value, especially at long horizons. Keep the baseline visible, label underperforming estimates experimental, and use the interval evidence instead of overstating precise predictions. Do not retune the parameters to this test and call it independent validation. Track a dated forward test from this release. Add verified publication-timestamped earnings, macro releases and historical headline sentiment only through a properly audited data pipeline; these are absent by default rather than fabricated.

Long horizon reliability is particularly uncertain: the median annual evaluation has only three nonoverlapping windows. Data come from Yahoo Finance, which can revise history. This sample uses a present-day stock list and is subject to survivorship bias.
