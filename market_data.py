"""Market data adapter. No invented prices. All dates and timestamps are explicit."""
import json
from pathlib import Path
from datetime import time
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
UNIVERSE = json.loads((ROOT / "data/universe.json").read_text())
FACTORS = {
    "Nifty 50": "^NSEI", "India VIX": "^INDIAVIX", "USD/INR": "INR=X",
    "Brent crude": "BZ=F", "WTI crude": "CL=F", "Gold": "GC=F",
    "Copper": "HG=F", "US 10Y yield": "^TNX", "Dollar index": "DX-Y.NYB",
    "S&P 500": "^GSPC", "Nasdaq": "^IXIC", "Nikkei 225": "^N225",
    "Hang Seng": "^HSI", "Nifty financial services": "^CNXFIN",
}
# Same-session values known at NSE close: only these domestic indices.
DOMESTIC = {"^NSEI", "^INDIAVIX", "^NSEBANK", "^CNXIT", "^CNXAUTO",
            "^CNXPHARMA", "^CNXFMCG", "^CNXMETAL", "^CNXFIN", "^CNXREALTY",
            "^CNXENERGY", "^CNXINFRA"}

def normalize_symbol(s):
    s = str(s).strip().upper()
    if not s: return ""
    return s if s.endswith(".NS") or s.startswith("^") else s + ".NS"

def number(x):
    try:
        x = float(x)
        return x if np.isfinite(x) else None
    except (TypeError, ValueError):
        return None

def clean_bars(frame, daily=True, completed=False):
    if frame is None or frame.empty: return pd.DataFrame()
    f = frame.copy()
    f.index = pd.DatetimeIndex(f.index)
    if f.index.tz is not None:
        if daily: f.index = f.index.tz_localize(None)
        else: f.index = f.index.tz_convert("Asia/Kolkata")
    elif not daily: f.index = f.index.tz_localize("Asia/Kolkata")
    if daily: f.index = f.index.normalize()
    f = f[~f.index.duplicated(keep="last")].sort_index()
    for c in f.columns: f[c] = pd.to_numeric(f[c], errors="coerce")
    if "Close" not in f: return pd.DataFrame()
    f = f.loc[f.Close.notna() & np.isfinite(f.Close) & (f.Close > 0)]
    if completed and daily:
        # Never use today's end-of-day observation for a training snapshot.
        today = pd.Timestamp.now(tz="Asia/Kolkata").tz_localize(None).normalize()
        f = f.loc[f.index < today]
    return f

def history(symbol, period="5y", interval="1d", start=None, completed=False):
    import yfinance as yf
    try:
        args = {"interval":interval, "auto_adjust":False, "actions":False,
                "timeout":12, "raise_errors":True}
        if start: args["start"] = start
        else: args["period"] = period
        return clean_bars(yf.Ticker(symbol).history(**args), interval=="1d", completed), None
    except Exception as exc:
        return pd.DataFrame(), f"{symbol}: {type(exc).__name__}: {str(exc)[:150]}"

def batch_history(symbols, start=None, period="1mo", completed=False, pause=0., chunk_size=12):
    import yfinance as yf
    symbols = list(dict.fromkeys(symbols))
    out, errors = {}, {}
    for i in range(0, len(symbols), chunk_size):
        if i and pause:
            import time as _time
            _time.sleep(pause)
        chunk = symbols[i:i+chunk_size]
        try:
            kwargs = dict(interval="1d", auto_adjust=False, group_by="ticker",
                          threads=4, progress=False, timeout=15)
            kwargs["start" if start else "period"] = start or period
            raw = yf.download(chunk, **kwargs)
            for s in chunk:
                try:
                    if isinstance(raw.columns,pd.MultiIndex):
                        f=raw[s] if s in raw.columns.get_level_values(0) else raw.xs(s,axis=1,level=1)
                    else: f=raw if len(chunk)==1 else pd.DataFrame()
                    f=clean_bars(f, completed=completed)
                    if not f.empty: out[s]=f
                    else: errors[s]="No usable daily prices"
                except Exception: errors[s]="Ticker absent from provider response"
        except Exception as exc:
            errors.update({s:f"{type(exc).__name__}: {str(exc)[:150]}" for s in chunk})
    return out, errors

def statement(symbol, key):
    import yfinance as yf
    attrs={"income":"income_stmt","balance":"balance_sheet","cashflow":"cashflow",
           "quarterly_income":"quarterly_income_stmt","quarterly_balance":"quarterly_balance_sheet",
           "quarterly_cashflow":"quarterly_cashflow"}
    try:
        f=getattr(yf.Ticker(symbol),attrs[key])
        return f if isinstance(f,pd.DataFrame) else pd.DataFrame(),None
    except Exception as exc:return pd.DataFrame(),f"{type(exc).__name__}: {str(exc)[:120]}"

def fundamentals(symbol):
    import yfinance as yf
    t = yf.Ticker(symbol)
    result, errors = {}, []
    for name, attr in [("info","info"),("income","income_stmt"),("balance","balance_sheet"),
                       ("cashflow","cashflow"),("quarterly_income","quarterly_income_stmt"),
                       ("quarterly_balance","quarterly_balance_sheet"),("quarterly_cashflow","quarterly_cashflow")]:
        try:
            value = getattr(t,attr)
            result[name] = value if value is not None else ({} if name=="info" else pd.DataFrame())
        except Exception as e:
            errors.append(f"{name}: {type(e).__name__}")
            result[name] = {} if name=="info" else pd.DataFrame()
    return result,errors

def news(symbol):
    import yfinance as yf
    from urllib.parse import urlparse
    result=[]
    try:
        for item in yf.Ticker(symbol).news or []:
            c=item.get("content",item)
            title=c.get("title")
            url=c.get("canonicalUrl") or c.get("clickThroughUrl") or c.get("link") or ""
            if isinstance(url,dict): url=url.get("url","")
            if not title or urlparse(url).scheme not in ("http","https"): continue
            publisher=c.get("provider",{}); publisher=publisher.get("displayName","") if isinstance(publisher,dict) else str(publisher)
            result.append({"title":str(title),"url":url,"publisher":publisher or c.get("publisher","Yahoo Finance"),
                           "date":str(c.get("pubDate",c.get("providerPublishTime","")))})
        return result,None
    except Exception as exc: return [],str(exc)[:150]

def close_stats(bars):
    if bars.empty: return {}
    p=bars.Close.dropna()
    return {"price":float(p.iloc[-1]),"change":float(p.pct_change().iloc[-1]) if len(p)>1 else None,
            "as_of":str(p.index[-1]),"year_high":float(p.tail(252).max()),"year_low":float(p.tail(252).min())}

def statement_table(frame):
    if not isinstance(frame,pd.DataFrame) or frame.empty: return pd.DataFrame()
    f=frame.copy().dropna(how="all")
    f.columns=[str(pd.Timestamp(c).date()) if not isinstance(c,str) or c[:4].isdigit() else str(c) for c in f.columns]
    return f.apply(pd.to_numeric,errors="coerce")/1e7

def value_for(frame, names):
    if not isinstance(frame,pd.DataFrame) or frame.empty: return None
    for n in names:
        if n in frame.index:
            row=frame.loc[n]
            if isinstance(row,pd.DataFrame): row=row.iloc[0]
            series=pd.to_numeric(row,errors="coerce").dropna()
            if len(series): return number(series.iloc[0])
    return None
