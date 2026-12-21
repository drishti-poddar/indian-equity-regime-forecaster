# EQUITAS V3 workflow audit

| Previous friction | Design response |
|:--|:--|
| 12+ top-level modules, unclear grouping | Five navigation destinations, plain English labels, direct links from home |
| Two forecasting modes mixed with original scenario simulation | Evidence-led endpoint forecasts, separate economic scenarios and methodology |
| Controls scattered, stocks chosen repeatedly | Shared active company context; inline selector and custom ticker; direct navigation buttons |
| Slow full-page reruns and hidden data fetches | Cache market data, only load active company/market section, batch comparison and screening |
| Normalised lines looked like actual share prices | Actual INR by default; explicit indexed view |
| Repeated mini chart below main chart | Removed range slider graph; Plotly zoom and period selector |
| Tiny finance tables with vertical scrolling | Full static tables and exports; screening selection capped to avoid huge pages |
| Dark/light inconsistencies and globe visual noise | White theme only, restrained typography, fewer decorative surfaces |
| Live data falsely implied despite delays | Real provider timestamps and unavailable states; no synthetic data |
| Manual drift and sentiment weight controls lacked validation | Replace with trained evidence; explanatory scenario shocks separate |
| Historic audit fixated on one selected date | Multiple chronological forecast origins, actual outcome exports, benchmark comparison |
| Arbitrary complex algorithms presumed more accurate | Baseline gate, pretest selection, explicit test underperformance |
| Long forecasts reported with too much precision | Interval coverage, independent-window count and dated forecast origins |
| Users could not see model inputs | Available/missing factor inventory, retained feature list, raw CSV evidence |
| Accounts, AI, watchlist and strategy tools added clutter | Removed from primary experience; no unsupported features or dead-end buttons |
| Fundamentals and forecasts mixed as a single number | Separate intrinsic valuation with editable assumptions from price estimate |
| Stock comparison and portfolio risk overlapped | Compare companies individually; Portfolio handles holdings and allocation |
| Data unavailable for custom ticker/model | Company pages support any valid NSE ticker; forecast only if trained |
| User had to find multiple code files across chats | One complete replacement ZIP and exact Colab/deployment sequence |

## Remaining limitations deliberately surfaced

Market data provider availability is not guaranteed. Intraday history depth is provider-limited. The current universe includes surviving names rather than all historical index constituents. Split-adjusted provider records can be restated. Financial-statement presentation uses provider labels and currencies; the supported universe is Indian NSE equities. DCF is a simplified educational model with disclosed assumptions, not an audited valuation. Financial ratios may use differing reporting periods. The live provider can rate-limit or delay requests. The training engine does not claim to account for every unknowable future event or unobserved market variable.
