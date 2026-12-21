"""EQUITAS | Independent Indian equity research.
Run from project root: streamlit run app.py
"""
import json, math, html
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import market_data as md

st.set_page_config(page_title="EQUITAS | Equity Research",page_icon="◈",layout="wide",initial_sidebar_state="collapsed")
st.markdown("""
<style>
:root{color-scheme:light}
.stApp{background:#fff;color:#172720}
[data-testid="stSidebar"],[data-testid="stSidebarCollapsedControl"]{display:none!important}
[data-testid="stHeader"]{display:none!important}
[data-testid="stAppViewContainer"] .block-container{max-width:1420px;padding:2.15rem 3.0rem 3rem}
h1,h2,h3{color:#182b23;letter-spacing:-.035em}
h1{font-family:Georgia,"Times New Roman",serif!important;font-weight:400!important;font-size:clamp(2.05rem,3.6vw,3.25rem)!important;line-height:1.12!important;margin-bottom:.3rem}
h2{font-family:Georgia,"Times New Roman",serif!important;font-weight:400!important;font-size:1.95rem!important}
h3{font-size:1.14rem!important;font-weight:650!important}
p{line-height:1.55}
[data-testid="stMetric"]{border:1px solid #e4e9e4;background:#fff;border-radius:8px;padding:1rem 1.1rem;min-height:126px;height:126px}
[data-testid="stMetricLabel"]{color:#68766d;font-size:.83rem}
[data-testid="stMetricValue"]{font-size:clamp(1.2rem,2vw,1.9rem);letter-spacing:-.04em;color:#1b3228}
[data-testid="stMetricDelta"]{font-size:.83rem}
[data-testid="stVerticalBlockBorderWrapper"]{border-color:#e0e6e0;border-radius:9px}
[data-testid="stButton"] button,[data-testid="stDownloadButton"] button{border-radius:6px;font-weight:600;min-height:2.65rem}
[data-testid="stButton"] button[kind="primary"]{background:#25483c;color:white;border-color:#25483c}
[data-testid="stRadio"] [role="radiogroup"]{gap:.4rem;flex-wrap:wrap}
[data-testid="stRadio"] label{padding:.18rem .38rem;border-radius:5px}
[data-testid="stRadio"] label:hover{background:#f4f6f3}
.st-key-page [role="radiogroup"]{gap:1.45rem!important}
.st-key-page [role="radiogroup"] label{padding:.45rem .1rem;border-radius:0;font-weight:600;border-bottom:2px solid transparent}
.st-key-page [role="radiogroup"] label:has(input:checked){border-color:#25483c;background:white}
.st-key-page [role="radiogroup"] label>div>div:first-child:not([data-testid="stMarkdownContainer"]){display:none!important}
.st-key-page [role="radiogroup"] label:has(input:focus-visible){outline:2px solid #a18450;outline-offset:2px}
@media(max-width:850px){.st-key-page [role="radiogroup"]{gap:.8rem!important}}

[data-testid="stSelectbox"] [data-baseweb="select"]>div,[data-testid="stMultiSelect"] [data-baseweb="select"]>div{border-radius:6px}
[data-testid="stTable"]{font-size:.87rem}
.brand{font-family:Georgia,serif;letter-spacing:.18em;font-size:1.7rem;line-height:1.2;color:#18392d;font-weight:600}
.brand-sub{font-size:.67rem;letter-spacing:.15em;color:#778378;margin-top:.32rem;text-transform:uppercase}
.eyebrow{font-size:.73rem;letter-spacing:.15em;font-weight:650;color:#586e60;text-transform:uppercase;margin-bottom:.1rem}
.hero-copy{font-size:1.01rem;max-width:800px;line-height:1.7;color:#596a60;margin:.1rem 0 .6rem}
.rule{height:1px;background:#e6ebe6;margin:.45rem 0 .9rem}
.mini{font-size:.77rem;color:#778178;line-height:1.5}
.section-spacer{height:1.2rem}
.hero-aside{border-left:2px solid #b49e69;padding:.45rem 0 .45rem 1.35rem;color:#53655a}
.hero-aside strong{font-family:Georgia,serif;font-size:1.5rem;color:#25483c;font-weight:400}
@media(max-width:850px){[data-testid="stAppViewContainer"] .block-container{padding:1.8rem 1.1rem 2rem}.brand{font-size:1.35rem}}
</style>
""",unsafe_allow_html=True)
ROOT=Path(__file__).resolve().parent
PALETTE=["#25483c","#a18450","#466b9c","#9a5e5c","#718671","#735e94","#326d75","#c18150"]
PAGES=["Market","Company","Forecasts","Compare","Portfolio"]
HORIZON_NAMES={1:"1 day",5:"1 week",21:"1 month",63:"3 months",126:"6 months",252:"1 year"}
def esc(x): return html.escape(str(x))
def money(x):
    v=md.number(x);return "Unavailable" if v is None else f"₹{v:,.2f}"
def pct(x,scale=100):
    v=md.number(x);return "Unavailable" if v is None else f"{v*scale:,.2f}%"
def val(x,suffix=""):
    v=md.number(x);return "Unavailable" if v is None else f"{v:,.2f}{suffix}"
def num_na(x):
    v=md.number(x);return np.nan if v is None else v
def cr(x):
    v=md.number(x);return "Unavailable" if v is None else f"₹{v/1e7:,.1f} cr"
def section(title,desc=None):
    st.markdown("<div class='section-spacer'></div>",unsafe_allow_html=True)
    st.subheader(title)
    if desc: st.caption(desc)
def title(kicker,heading,desc):
    st.markdown(f"<div class='eyebrow'>{esc(kicker)}</div>",unsafe_allow_html=True)
    st.title(heading)
    st.markdown(f"<p class='hero-copy'>{esc(desc)}</p>",unsafe_allow_html=True)
def nav(page):
    st.session_state["page"]=page
def set_company(symbol,page="Company"):
    st.session_state["active_symbol"]=symbol
    st.session_state["page"]=page
    for k in ("company_symbol","forecasts_symbol"):
        if k in st.session_state: del st.session_state[k]

@st.cache_data(ttl=300,show_spinner=False)
def bars(s,p="5y",i="1d"): return md.history(s,p,i)
@st.cache_data(ttl=900,show_spinner=False)
def batch(symbols,p="1mo"): return md.batch_history(list(symbols),period=p)
@st.cache_data(ttl=3600,show_spinner=False)
def fund(s): return md.fundamentals(s)
@st.cache_data(ttl=3600,show_spinner=False)
def one_statement(s,key): return md.statement(s,key)
@st.cache_data(ttl=900,show_spinner=False)
def headlines(s): return md.news(s)
@st.cache_data(ttl=3600,show_spinner=False)
def infos(s):
    import yfinance as yf
    try: return yf.Ticker(s).info or {}
    except Exception: return {}
@st.cache_data(ttl=3600,show_spinner=False)
def divs(s):
    import yfinance as yf
    try: return yf.Ticker(s).dividends
    except Exception: return pd.Series(dtype=float)
@st.cache_data(show_spinner=False)
def archived_market():
    p=ROOT/"data/market_snapshot.csv"
    if not p.exists():return {}
    df=pd.read_csv(p,parse_dates=["date"])
    return {s:g.set_index("date")[["Close"]].sort_index() for s,g in df.groupby("symbol")}
def get_bundle():
    # V3 is preferred only when schema and actual records exist.
    for path,version in [(ROOT/"data/forecast_v3.json",3),(ROOT/"data/forecast_v2.json",2)]:
        if not path.exists(): continue
        try:
            b=json.loads(path.read_text())
            if b.get("schema_version")==version and isinstance(b.get("records"),dict) and b["records"]:
                return b,version
        except (ValueError,OSError): continue
    return {"records":{}},0
BUNDLE,VERSION=get_bundle()
try: V2=json.loads((ROOT/"data/forecast_v2.json").read_text())
except (ValueError,OSError): V2={"records":{}}
def records_for(symbol):
    # Missing V3 combinations may fall back to known historical V2 snapshots.
    fallback={h:{**r,"record_version":2} for h,r in V2.get("records",{}).get(symbol,{}).items()}
    primary={h:{**r,"record_version":VERSION} for h,r in BUNDLE.get("records",{}).get(symbol,{}).items()}
    return {**fallback,**primary}
def download_csv(df,name):
    st.download_button("Download CSV",df.to_csv(index=True).encode(),name,mime="text/csv",key="download_"+name)
def stock_pick(key):
    default=st.session_state.get("active_symbol","TCS.NS")
    options=list(md.UNIVERSE)
    if default not in options: options.insert(0,default)
    a,b=st.columns([2,1])
    with a:
        selected=st.selectbox("Choose a company",options,index=options.index(default),key=key+"_symbol",
                              format_func=lambda x:x.removesuffix(".NS"))
    with b:
        with st.form(key+"_custom",border=False):
            raw=st.text_input("Or enter an NSE ticker",placeholder="e.g. TCS")
            submitted=st.form_submit_button("Open company")
        if submitted and raw.strip():
            st.session_state["active_symbol"]=md.normalize_symbol(raw)
            # Cannot change a widget key after it has been instantiated.
            st.session_state["pending_symbol_reset"]=key+"_symbol"
            st.rerun()
    st.session_state["active_symbol"]=selected
    return selected
if "pending_symbol_reset" in st.session_state:
    st.session_state.pop(st.session_state.pop("pending_symbol_reset"),None)

def chart(fig, key, height=400, ytitle=None, xtitle=None):
    fig.update_layout(height=height,margin=dict(l=10,r=16,t=52 if len(fig.data)>1 else 20,b=40),
        template="plotly_white",paper_bgcolor="white",plot_bgcolor="white",
        font=dict(family="Arial",size=12,color="#45574d"),hovermode="x unified",
        legend=dict(orientation="h",yanchor="bottom",y=1.01,x=0),
        dragmode="zoom",colorway=PALETTE,
        xaxis=dict(showgrid=False,showline=True,linecolor="#e2e8e2",title=xtitle,rangeslider=dict(visible=False),automargin=True),
        yaxis=dict(gridcolor="#eff2ef",zerolinecolor="#e5e9e5",title=ytitle,automargin=True),
        autosize=True)
    st.plotly_chart(fig,width="stretch",key=key,
        config={"scrollZoom":True,"displaylogo":False,"responsive":True,
                "modeBarButtonsToRemove":["lasso2d","select2d"]})
def line(series,key,ytitle="Price (₹)",height=385):
    fig=go.Figure()
    for i,(label,s) in enumerate(series.items()):
        fig.add_trace(go.Scatter(x=s.index,y=s.values,name=label,mode="lines",
            line=dict(color=PALETTE[i%len(PALETTE)],width=2),connectgaps=False))
    chart(fig,key,height,ytitle)
def table(df,fmt=None):
    if df is None or df.empty: st.info("No data available.");return
    clean=df.copy()
    if fmt:
        for col,fn in fmt.items():
            if col in clean: clean[col]=clean[col].map(fn)
    st.table(clean.astype(object).where(pd.notna(clean), "—").astype(str))
def period_picker(key):
    options={"1 day":("1d","5m"),"1 week":("5d","15m"),"1 month":("1mo","30m"),
             "3 months":("3mo","1d"),"1 year":("1y","1d"),"5 years":("5y","1d"),"Max":("max","1d")}
    sel=st.radio("Chart period",list(options),index=5,horizontal=True,key=key)
    return options[sel]

# Global navigation. No sidebar, nested menu or hidden destination.
if "page" not in st.session_state:st.session_state.page="Market"
left,right=st.columns([1.1,3.5],vertical_alignment="center")
with left:
    st.markdown('<div class="brand">EQUITAS<span style="color:#a18450">.</span></div><div class="brand-sub">Indian equity research</div>',unsafe_allow_html=True)
with right:
    st.radio("Navigation",PAGES,horizontal=True,key="page",label_visibility="collapsed")
st.markdown("<div class='rule'></div>",unsafe_allow_html=True)

def market():
    title("Market overview","Research begins here.","Understand a company, compare its peers and explore the uncertainty behind its future price. One independent workspace for Indian equities.")
    a,b=st.columns([3,1.1],vertical_alignment="center")
    with a:
        c1,c2,c3=st.columns(3)
        c1.button("Research a company",type="primary",width="stretch",on_click=nav,args=("Company",))
        c2.button("Explore forecasts",width="stretch",on_click=nav,args=("Forecasts",))
        c3.button("Compare companies",width="stretch",on_click=nav,args=("Compare",))
    with b:
        st.markdown('<div class="hero-aside"><strong>Drishti Poddar</strong><div class="mini">Creator · Christ University, Bengaluru</div></div>',unsafe_allow_html=True)
    section("Markets at a glance","A dated, real market snapshot loads instantly. Refresh to request the latest available provider quotes.")
    symbols={"NIFTY 50":"^NSEI","NIFTY Bank":"^NSEBANK","India VIX":"^INDIAVIX","USD/INR":"INR=X"}
    default_data=archived_market()
    refresh=st.button("Refresh market data",key="refresh_market")
    if refresh:
        requested=tuple(dict.fromkeys(list(md.FACTORS.values())+list(symbols.values())+[v["benchmark"] for v in md.UNIVERSE.values()]))
        with st.spinner("Requesting latest available prices…"):
            latest,errors=batch(requested,"1y")
        st.session_state["market_latest"]=(latest,errors)
    latest,issues=st.session_state.get("market_latest",({},{}))
    data={**default_data,**latest}
    st.caption("Quote source: "+("latest provider response with dated archived observations for any missing series" if latest else "archived real training data. Use Refresh market data for latest available observations")+".")
    cols=st.columns(4)
    for c,(name,s) in zip(cols,symbols.items()):
        q=md.close_stats(data.get(s,pd.DataFrame()))
        c.metric(name,val(q.get("price")),pct(q.get("change")) if q.get("change") is not None else None,
                 help=f"Provider timestamp: {q.get('as_of','unavailable')}")
    stamps=[str(f.index[-1].date()) for f in data.values() if not f.empty]
    if stamps:st.caption("Most recent market observation: "+max(stamps)+". Individual timestamps appear in each metric's information tooltip.")
    if issues: st.caption("One or more series are unavailable. Missing data is never replaced with invented values.")
    section("Explore the market")
    view=st.radio("Market workspace",["Sector performance","Macro indicators","Stock screener"],horizontal=True,key="market_mode",label_visibility="collapsed")
    if view=="Sector performance":
        sector={v["sector"]:v["benchmark"] for v in md.UNIVERSE.values() if v["benchmark"]!="^NSEI"}
        sector["Market benchmark"]="^NSEI"
        a,b=st.columns([1,2])
        with a: timeframe=st.selectbox("Performance period",["1 month","3 months","1 year"],key="sector_period")
        p={"1 month":"1mo","3 months":"3mo","1 year":"1y"}[timeframe]
        limit={"1mo":22,"3mo":64,"1y":253}[p]
        st.caption("Periods approximate 21, 63 or 252 trading sessions, depending on the selection. Series may end on different dates.")
        ds={s:f.tail(limit) for s,f in data.items()}
        rows=[]
        for name,s in sector.items():
            f=ds.get(s,pd.DataFrame())
            if len(f)>1: rows.append((name,float((f.Close.iloc[-1]/f.Close.iloc[0]-1)*100),str(f.index[-1].date())))
        if rows:
            df=pd.DataFrame(rows,columns=["Sector","Return %","As of"]).sort_values("Return %")
            fig=go.Figure(go.Bar(x=df["Return %"],y=df.Sector,orientation="h",marker_color=["#25483c" if x>=0 else "#a15e5d" for x in df["Return %"]]))
            chart(fig,"sectors",330,xtitle="Price return (%)")
            table(df.sort_values("Return %",ascending=False),{"Return %":lambda x:pct(x,1)})
        else:st.warning("Sector prices could not be loaded. Try again later.")
    elif view=="Macro indicators":
        ds=data
        rows=[]
        for label,sym in md.FACTORS.items():
            f=ds.get(sym,pd.DataFrame())
            if len(f)>5:
                last=f.Close.iloc[-1];prior=f.Close.iloc[-6]
                rows.append({"Indicator":label,"Latest":last,"5 session change %":100*(last/prior-1),
                "Last observation":str(f.index[-1].date())})
            else:rows.append({"Indicator":label,"Latest":None,"5 session change %":None,"Last observation":"Unavailable"})
        table(pd.DataFrame(rows).round(2));st.caption("Rates and index levels use source units; five-session change is relative percentage change. Different markets close at different times.")
    else:
        screener()
    section("Forecasting evidence")
    r=BUNDLE["records"]
    combos=sum(len(x) for x in r.values())
    a,b,c=st.columns(3);a.metric("Model version",f"V{VERSION}" if VERSION else "Not trained")
    b.metric("Stocks evaluated",len(r));c.metric("Forecast periods evaluated",combos)
    st.caption("Training and evaluation are separate from market snapshots. See Forecasts for actual test results. V2 snapshots remain available when V3 is missing.")
    st.button("View model results",width="stretch",on_click=nav,args=("Forecasts",))

def screener():
    sectors=sorted(set(v["sector"] for v in md.UNIVERSE.values()))
    a,b,c=st.columns([1.4,1,1])
    with a: sector=st.selectbox("Industry",["All"]+sectors,key="screen_sector")
    with b: threshold=st.number_input("Minimum 3 month return (%)",value=-100.0,min_value=-100.0,max_value=500.0)
    with c: volmax=st.number_input("Maximum annual volatility (%)",value=100.0,min_value=1.0,max_value=1000.0)
    pool=[s for s,v in md.UNIVERSE.items() if sector=="All" or v["sector"]==sector]
    selected=st.multiselect("Companies to scan (up to 30)",pool,default=pool[:min(12,len(pool))],max_selections=30,key="screen_symbols")
    financial=st.checkbox("Include valuation and profitability (up to 12 companies)",key="screen_fin")
    if not selected:st.info("Choose companies to screen.");return
    if financial and len(selected)>12:st.warning("Select 12 or fewer companies for fundamental screening.");return
    if not st.button("Run screener",type="primary",key="screen_run"): 
        stored=st.session_state.get("screen_results")
        if not stored or stored[0]!=(tuple(selected),financial):return
        df=stored[1]
    else:
        with st.spinner("Collecting market data…"):
            data,errors=batch(tuple(selected),"1y")
            rows=[]
            for s,f in data.items():
                if len(f)<64:continue
                p=f.Close; rr=p.pct_change().dropna()
                row={"Company":s,"Sector":md.UNIVERSE.get(s,{}).get("sector","Other"),"Price ₹":p.iloc[-1],
                     "3m return %":(p.iloc[-1]/p.iloc[-64]-1)*100,"Volatility %":rr.tail(252).std()*np.sqrt(252)*100,"Date":str(p.index[-1].date())}
                if financial:
                    inf=infos(s);row["P/E"]=md.number(inf.get("trailingPE"));roe=md.number(inf.get("returnOnEquity"));row["ROE %"]=roe*100 if roe is not None else None
                rows.append(row)
            df=pd.DataFrame(rows)
            st.session_state["screen_results"]=((tuple(selected),financial),df)
            if errors:st.caption(f"{len(errors)} provider series unavailable.")
    if df.empty:st.info("No usable data returned.");return
    out=df[(df["3m return %"]>=threshold)&(df["Volatility %"]<=volmax)]
    if financial and "P/E" in out:
        maxpe=st.number_input("Maximum P/E (positive only)",value=100.0,min_value=1.0)
        minroe=st.number_input("Minimum ROE (%)",value=-100.0)
        out=out[(out["P/E"]>0)&(out["P/E"]<=maxpe)&(out["ROE %"]>=minroe)]
    st.caption(f"{len(out)} of {len(df)} available companies match your filters. Not investment recommendations.")
    if out.empty:return
    table(out.round(2).reset_index(drop=True))
    download_csv(out,"screener.csv")
    pick=st.selectbox("Open a screened company",out.Company.tolist())
    st.button("View company research",on_click=set_company,args=(pick,"Company"),key="screen_open")

def company():
    title("Company research","Know the business.","Explore prices, financial statements, fundamental metrics and valuation assumptions in one place.")
    s=stock_pick("company")
    choice=st.radio("Company sections",["Price & overview","Financial statements","Valuation","News"],horizontal=True,key="company_mode")
    if choice=="Price & overview":
        with st.spinner("Loading prices and company profile…"):
            f,err=bars(s,"1y");info=infos(s)
        st.markdown("## "+esc(info.get("longName",s)))
        st.caption(f"{s} · {info.get('sector') or md.UNIVERSE.get(s,{}).get('sector','Sector unavailable')}")
        q=md.close_stats(f);cols=st.columns(4)
        cols[0].metric("Last available close",money(q.get("price")),pct(q.get("change")) if q.get("change") is not None else None)
        cols[1].metric("Market capitalisation",cr(info.get("marketCap")))
        cols[2].metric("Trailing P/E",val(info.get("trailingPE"),"×"))
        cols[3].metric("Forward P/E",val(info.get("forwardPE"),"×"))
        st.caption("Daily price timestamp: "+q.get("as_of","Unavailable")+" · Financial ratios are provider snapshots.")
        section("Price history","Actual share prices in rupees. Drag to zoom, scroll inside chart or double click to reset. Intraday retention depends on the provider.")
        p,i=period_picker("company_period")
        with st.spinner("Loading selected period…"):hist,e=bars(s,p,i)
        if hist.empty:st.warning(e or "No observations for the selected period.")
        else:
            kind=st.radio("Chart style",["Line","Candlestick"],horizontal=True,key="company_chart")
            if kind=="Candlestick" and {"Open","High","Low","Close"}.issubset(hist.columns):
                fig=go.Figure(go.Candlestick(x=hist.index,open=hist.Open,high=hist.High,low=hist.Low,close=hist.Close,
                    increasing_line_color="#25483c",decreasing_line_color="#a15e5d",name=s));chart(fig,"company_candle",440,"Price (₹)")
            else:line({s:hist.Close},"company_price",height=440)
            st.caption(f"Showing {len(hist):,} observations from {hist.index[0]} to {hist.index[-1]}. Intraday quotes may be delayed.")
            download_csv(hist,"company_prices.csv")
        section("Business fundamentals")
        metrics={"Return on equity":pct(info.get("returnOnEquity")),"Profit margin":pct(info.get("profitMargins")),
           "Operating margin":pct(info.get("operatingMargins")),"Debt / equity (provider %)":val(info.get("debtToEquity"),"%"),
           "Revenue growth":pct(info.get("revenueGrowth")),"Annual dividend per share":money(info.get("dividendRate")),
           "Dividend payout ratio":pct(info.get("payoutRatio")),"Price / book":val(info.get("priceToBook"),"×")}
        cols=st.columns(4)
        for j,(k,v) in enumerate(metrics.items()):cols[j%4].metric(k,v)
        section("Price and trading indicators")
        if not f.empty:
            p=f.Close.dropna();delta=p.diff()
            up=delta.clip(lower=0).ewm(alpha=1/14,adjust=False,min_periods=14).mean()
            down=(-delta.clip(upper=0)).ewm(alpha=1/14,adjust=False,min_periods=14).mean()
            rsi=100-100/(1+up/down.replace(0,np.nan))
            dma=p.tail(200).mean() if len(p)>=200 else np.nan
            vs=p.iloc[-1]/dma-1 if np.isfinite(dma) and dma>0 else np.nan
            vr=f.Volume.tail(5).mean()/f.Volume.tail(60).mean() if "Volume" in f and len(f)>=60 and f.Volume.tail(60).mean()>0 else np.nan
            a,b,c,dcol=st.columns(4);a.metric("14 session RSI",val(rsi.iloc[-1]));b.metric("Versus 200 day average",pct(vs));c.metric("5 / 60 day volume ratio",val(vr,"×"));dcol.metric("52 week highest close",money(q.get("year_high")))
            st.caption("Calculated from available daily price history; these are descriptive indicators, not automatic trading signals.")
        if info.get("longBusinessSummary"):st.write(info["longBusinessSummary"])
        a,b=st.columns(2)
        a.button("View stock forecasts",type="primary",width="stretch",on_click=set_company,args=(s,"Forecasts"))
        b.button("Compare with peers",width="stretch",on_click=nav,args=("Compare",))
        report=f"# EQUITAS company profile\n\n{s} | {info.get('longName','')}\n\nPrice: {money(q.get('price'))}\nDate: {q.get('as_of','Unavailable')}\n\n"+"\n".join(f"* {k}: {v}" for k,v in metrics.items())+"\n\nSource: Yahoo Finance; data may be delayed. Research only."
        st.download_button("Download company research note",report,"company_research.md",mime="text/markdown")
    elif choice=="Financial statements":
        financials(s)
    elif choice=="Valuation":
        valuation(s)
    else:
        section("Latest company headlines","Published news links are informational, not a validated historical predictive signal.")
        with st.spinner("Loading news…"):items,err=headlines(s)
        if not items:st.info("No headlines returned by the provider.")
        for item in items[:15]:
            with st.container(border=True):
                st.markdown("**"+esc(item["title"])+"**")
                st.caption(f"{item['publisher']} · {item['date']}")
                st.link_button("Read original article",item["url"])

def financials(s):
    a,b=st.columns([1,2])
    with a:frequency=st.radio("Reporting period",["Annual","Quarterly"],horizontal=True,key="fin_frequency")
    with b:typ=st.radio("Statement",["Income statement","Balance sheet","Cash flow","Dividends"],horizontal=True,key="fin_statement")
    if typ=="Dividends":
        dividends=divs(s)
        if dividends.empty:st.info("No dividend history returned.");return
        annual=dividends.groupby(dividends.index.year).sum()
        fig=go.Figure(go.Bar(x=annual.index.astype(str),y=annual.values,marker_color=PALETTE[0]))
        chart(fig,"dividend_graph",350,"Dividend per share (₹)")
        table(annual.rename("Dividend per share ₹").to_frame().round(2))
        return
    key={"Income statement":"income","Balance sheet":"balance","Cash flow":"cashflow"}[typ]
    with st.spinner("Loading selected financial statement…"):
        raw,err=one_statement(s,("quarterly_" if frequency=="Quarterly" else "")+key)
    if err:st.caption(err)
    f=md.statement_table(raw)
    if f.empty:st.info("This statement was not returned by the data provider.");return
    groups={"income":["Total Revenue","EBITDA","Operating Income","Net Income"],
            "balance":["Total Assets","Total Liabilities Net Minority Interest","Stockholders Equity"],
            "cashflow":["Operating Cash Flow","Investing Cash Flow","Financing Cash Flow","Free Cash Flow"]}[key]
    fig=go.Figure()
    for j,k in enumerate(groups):
        if k in f.index:fig.add_trace(go.Bar(x=list(reversed(f.columns)),y=f.loc[k].iloc[::-1].values,name=k,marker_color=PALETTE[j]))
    if len(fig.data):fig.update_layout(barmode="group");chart(fig,"statement_chart",385,"₹ crore")
    st.caption("Financial statements in ₹ crore, as returned by Yahoo Finance. Missing rows are not estimated.")
    table(f.round(2));download_csv(f,"financial_statement.csv")

def valuation(s):
    with st.spinner("Loading valuation inputs…"):d,errors=fund(s)
    info=d["info"];sector=info.get("sector") or md.UNIVERSE.get(s,{}).get("sector")
    pe={k:md.number(info.get(v)) for k,v in {"Trailing P/E":"trailingPE","Forward P/E":"forwardPE"}.items()}
    section("Market valuation")
    if any(v is not None for v in pe.values()):
        fig=go.Figure(go.Bar(x=list(pe),y=list(pe.values()),marker_color=[PALETTE[0],PALETTE[1]]))
        chart(fig,"pe_chart",260,"Price / earnings ratio")
    a,b=st.columns(2);a.metric("Price / book",val(info.get("priceToBook"),"×"));b.metric("Dividend payout ratio",pct(info.get("payoutRatio")))
    section("Intrinsic valuation","Edit assumptions to understand how estimated value changes. Estimates are not statistical price forecasts.")
    banking=sector in ("Banking","Financial Services","Financial services")
    if banking:
        st.info("For banks and financial businesses, a dividend model is more interpretable than an enterprise cash flow model. A dividend model may be unsuitable if dividends are irregular.")
        dv=md.number(info.get("dividendRate"))
        a,b,c=st.columns(3)
        with a:d0=st.number_input("Expected current annual dividend / share (₹)",min_value=0.,value=float(dv or 0.))
        with b:r=st.number_input("Cost of equity (%)",min_value=0.1,max_value=50.,value=12.)/100
        with c:g=st.number_input("Dividend growth (%)",min_value=-20.,max_value=30.,value=5.)/100
        if r<=g:st.error("Cost of equity must exceed perpetual growth.");return
        st.metric("Estimated dividend value per share",money(d0*(1+g)/(r-g)))
        st.caption("Gordon growth model. The default rates are editable illustrative assumptions; a zero dividend does not mean the company is worthless.")
        return
    cf=d["cashflow"];ocf=md.value_for(cf,["Operating Cash Flow"]);capex=md.value_for(cf,["Capital Expenditure"])
    interest=md.value_for(d["income"],["Interest Expense"]);tax=0.25
    proxy=ocf-abs(capex)+abs(interest)*(1-tax) if None not in (ocf,capex,interest) else None
    debt=md.value_for(d["balance"],["Total Debt"]);cash=md.value_for(d["balance"],["Cash Cash Equivalents And Short Term Investments","Cash And Cash Equivalents"])
    shares=md.number(info.get("sharesOutstanding"))
    st.caption("Default FCFF proxy uses operating cash flow less capital expenditure plus estimated after-tax interest (25% assumed tax), when all inputs exist. Verify cash flow classification before using.")
    a,b,c=st.columns(3)
    with a:base=st.number_input("Base free cash flow to firm (₹ crore)",value=float(proxy/1e7 if proxy is not None else 0.))
    with b:net=st.number_input("Net debt (₹ crore)",value=float((debt-cash)/1e7 if debt is not None and cash is not None else 0.))
    with c:shares_cr=st.number_input("Shares outstanding (crore)",value=float(shares/1e7 if shares is not None else 0.),min_value=0.)
    if proxy is None or debt is None or cash is None or shares is None:st.warning("Some company inputs are missing. Enter verified values manually before interpreting the result.")
    a,b,c=st.columns(3)
    with a:g=st.slider("Annual cash flow growth (%)",-20.,30.,8.)/100
    with b:w=st.slider("Discount rate / WACC (%)",1.,30.,12.)/100
    with c:t=st.slider("Terminal growth (%)",-5.,10.,4.)/100
    if base<=0 or shares_cr<=0 or w<=t:st.info("Enter positive cash flow and shares; discount rate must exceed terminal growth.");return
    def dcf(growth,discount):
        if discount<=t:return np.nan
        fs=np.array([base*(1+growth)**i for i in range(1,6)])
        ev=sum(fs/(1+discount)**np.arange(1,6))+fs[-1]*(1+t)/(discount-t)/(1+discount)**5
        return (ev-net)/shares_cr
    a,b,c=st.columns(3);a.metric("Lower growth case",money(dcf(g-.03,w+.01)));b.metric("Base case",money(dcf(g,w)));c.metric("Higher growth case",money(dcf(g+.03,w-.01)))
    st.caption("Five explicit yearly cash flows and a perpetuity. Scenario assumptions vary growth and WACC; they are not probabilities.")
    r=[w-.02,w-.01,w,w+.01,w+.02];gs=[g-.04,g-.02,g,g+.02,g+.04]
    matrix=pd.DataFrame([[dcf(k,i) for k in gs] for i in r],index=[f"WACC {i:.0%}" for i in r],columns=[f"Growth {k:.0%}" for k in gs])
    section("Valuation sensitivity (₹ / share)");table(matrix.round(2))

def model_table(records):
    rows=[]
    for s,rs in records.items():
        for h,r in rs.items():
            m=r["metrics"]
            rows.append({"Ticker":s,"Sessions":int(h),"Model":m["model"],"Error %":m["test_mape_pct"],
                "Baseline error %":m["flat_mape_pct"],"80% coverage %":m["coverage_pct"],
                "Independent windows":m.get("nonoverlap_test_origins",0)})
    return pd.DataFrame(rows)

def forecasts():
    title("Stock forecasts","Forecasts, with evidence.","Explore estimated future price ranges, the errors seen in historical testing, and how market assumptions affect risk.")
    mode=st.radio("Forecast workspace",["Price estimates","Economic scenarios","Model evidence"],horizontal=True,key="forecast_mode")
    if mode=="Model evidence":
        evidence();return
    s=stock_pick("forecasts")
    if mode=="Economic scenarios":scenarios(s);return
    rs=records_for(s)
    if not rs:
        st.info("No trained forecasts are available for this company. Custom stocks can be included in the Colab training run. There is no simulated fallback.");return
    horizons=sorted(map(int,rs))
    a,b=st.columns([1,2])
    with a:h=st.selectbox("Forecast period (trading sessions)",horizons,index=horizons.index(21) if 21 in horizons else 0,
                         format_func=lambda x:f"{HORIZON_NAMES.get(x,str(x))} · {x} sessions")
    r=rs[str(h)];m=r["metrics"];asof=r["as_of"];base=r["base_close"];record_version=r["record_version"]
    age=(pd.Timestamp.now(tz="Asia/Kolkata").tz_localize(None).normalize()-pd.Timestamp(asof)).days
    with b:
        st.caption(f"Model V{record_version} • forecast origin: {asof} closing price • {h} trading sessions after that date.")
        if record_version!=VERSION:st.info("This period is only available as a V2 historical snapshot. V3 has not been trained for it.")
        if age>4:st.warning(f"This snapshot is {age} calendar days old. Retrain for a fresh forecast; do not treat it as starting today.")
    c1,c2,c3=st.columns(3)
    c1.metric("Starting close",money(base))
    c2.metric("Experimental estimate" if m["test_mape_pct"]>m["flat_mape_pct"] else "Median estimate",money(r["median"]),pct(r["median"]/base-1))
    c3.metric("Estimated 80% price range",f"₹{r['low']:,.0f} to ₹{r['high']:,.0f}")
    fig=go.Figure()
    # Only known endpoints; no fabricated daily path or cone.
    fig.add_trace(go.Scatter(x=[0],y=[base],mode="markers",marker=dict(size=11,color="#172720"),name="Observed starting close"))
    fig.add_trace(go.Scatter(x=[h,h],y=[r["low"],r["high"]],mode="lines",line=dict(width=16,color="#d7e3d9"),name="Estimated 80% range"))
    if "low_50" in r:
        fig.add_trace(go.Scatter(x=[h,h],y=[r["low_50"],r["high_50"]],mode="lines",line=dict(width=9,color="#9fb7a6"),name="Estimated 50% range"))
    fig.add_trace(go.Scatter(x=[h],y=[r["median"]],mode="markers",marker=dict(size=13,color="#25483c",symbol="diamond"),name="Median estimate"))
    fig.add_trace(go.Scatter(x=[h],y=[base],mode="markers",marker=dict(size=11,color="#a18450",symbol="diamond-open"),name="Unchanged price benchmark"))
    fig.update_xaxes(tickmode="array",tickvals=[0,h],ticktext=["Starting close",f"{h} sessions later"],range=[-.12*h,1.12*h])
    chart(fig,"forecast_endpoint",350,"Price (₹)")
    st.caption("This is an endpoint estimate, not a predicted daily path. The open gold diamond is the unchanged price benchmark. Range labels describe intended coverage, not guaranteed probabilities.")
    section("How reliable was it?")
    a,b,c=st.columns(3)
    a.metric("Average test error",pct(m["test_mape_pct"],1))
    b.metric("Unchanged price benchmark",pct(m["flat_mape_pct"],1))
    c.metric("Actual prices inside 80% range",pct(m["coverage_pct"],1))
    if m["test_mape_pct"]>m["flat_mape_pct"]:
        st.warning("The selected model did not outperform the unchanged price benchmark in the retrospective test. Treat its estimate as low confidence.")
    elif m["model"].lower()=="unchanged price":
        st.info("A simple unchanged price baseline was selected; more complex candidates did not establish sufficient validation improvement.")
    if m.get("nonoverlap_test_origins",0)<10:
        st.warning("Few non-overlapping evaluation windows. Long-horizon error and coverage estimates are especially uncertain.")
    st.caption(f"Selected model: {m['model']} · test period {m['test_start']} to {m['test_end']} · {m['test_origins']} origins, {m.get('nonoverlap_test_origins',0)} non-overlapping windows.")
    if record_version==3:st.caption(f"{r.get('feature_count',0)} inputs retained; {r.get('current_feature_availability',0):.0f}% available at snapshot. See Model evidence.")
    section("All trained periods")
    rows=[{"Period":HORIZON_NAMES.get(int(k),k),"Version":"V"+str(v["record_version"]),"Median":money(v["median"]),
        "80% low":money(v["low"]),"80% high":money(v["high"]),
        "Test error":pct(v["metrics"]["test_mape_pct"],1)} for k,v in sorted(rs.items(),key=lambda z:int(z[0]))]
    table(pd.DataFrame(rows))
    if record_version==3 and r.get("features"):
        section("Inputs used for this forecast");st.write(", ".join(r["features"]))
    if record_version==3:
        path=ROOT/"data/forecast_backtest_details.csv"
        if path.exists():
            with st.expander("Historical forecast origins and actual outcomes"):
                df=pd.read_csv(path);bt=df[(df.ticker==s)&(df.horizon==h)].copy()
                if not bt.empty:
                    bt["target_date"]=pd.to_datetime(bt.target_date)
                    bt=bt.sort_values("target_date").set_index("target_date")
                    line({"Actual":bt.actual,"Forecast":bt.forecast,"Unchanged price":bt.baseline},"backtest_chart")
                    download_csv(bt,"stock_backtest.csv")
    st.caption("No guarantee of future performance. Historical price revisions and survivor selection can affect retrospective results.")

def evidence():
    section("Model evaluation","The model selection, interval calibration and test periods are chronologically separated. Historical results are retrospective, not a newly untouched prospective trial.")
    df=model_table(BUNDLE["records"])
    if df.empty:st.info("Train the notebook to populate model evidence.");return
    grouped=df.groupby("Sessions")[["Error %","Baseline error %","80% coverage %"]].mean().reset_index()
    wins=int((df["Error %"]<df["Baseline error %"]-1e-8).sum())
    ties=int((abs(df["Error %"]-df["Baseline error %"])<=1e-8).sum())
    losses=len(df)-wins-ties
    st.caption(f"Against the unchanged-price benchmark: {wins} wins, {ties} ties, {losses} losses across {len(df)} evaluated combinations.")
    a,b,c=st.columns(3)
    a.metric("Evaluated stocks",df.Ticker.nunique());b.metric("Mean price error",pct(df["Error %"].mean(),1));c.metric("Mean 80% range coverage",pct(df["80% coverage %"].mean(),1))
    fig=go.Figure()
    fig.add_trace(go.Bar(x=grouped.Sessions.astype(str),y=grouped["Error %"],name=f"EQUITAS V{VERSION}",marker_color=PALETTE[0]))
    fig.add_trace(go.Bar(x=grouped.Sessions.astype(str),y=grouped["Baseline error %"],name="Unchanged price",marker_color="#b8c1b9"))
    fig.update_layout(barmode="group");chart(fig,"model_evidence",340,"Mean price error (%)","Trading sessions") 
    table(grouped.round(2))
    st.caption("Equal weighting of stock and horizon combinations. The benchmark assumes no change from the origin price. Coverage is the fraction of actual outcomes within the reported range.")
    if VERSION==3:
        st.write("**Inputs requested:** "+", ".join(BUNDLE.get("factor_requested",[])))
        st.write("**Inputs available:** "+", ".join(BUNDLE.get("factor_available",[])))
        missing=BUNDLE.get("factor_missing",[])
        if missing:st.warning("Unavailable historical series: "+", ".join(missing))
        st.write("**Historical publication-dated fundamentals/news:** "+("User-supplied data included." if BUNDLE.get("optional_publication_data") else "Not supplied. Today's P/E, earnings, and headlines are not backfilled into historical tests."))
    else:st.info("V2 uses price-based candidates. Run the included V3 training notebook to add historical sector and macro inputs.")
    st.write("**Model candidates:** unchanged price, shrunk trend, regularised linear regression and gradient boosting in V3. Models are chosen from pre-test performance; complex models are not guaranteed to win.")
    st.write("**Known limitations:** market shocks, data revisions, non-independence of long-horizon samples, current-universe survivorship bias, dividend and split conventions, incomplete historical publication data and the risk that historical relationships change.")
    st.write("**Data source:** Yahoo Finance via yfinance. Forecasts use split-adjusted closing prices excluding dividend adjustment. Generated: "+str(BUNDLE.get("generated_at","Unavailable")))
    download_csv(df,"model_evidence.csv")
    for name in ["forecast_validation_summary.csv","forecast_training_failures.csv","feature_coverage.csv"]:
        p=ROOT/"data"/name
        if p.exists():st.download_button("Download "+name,p.read_bytes(),name,mime="text/csv",key="evid_"+name)

def scenarios(s):
    section("Economic scenario simulator","Estimate statistical sensitivity to market shocks using aligned historical daily changes. This is a one-session association, not a causal or trained price forecast.")
    factors={"Nifty 50":"^NSEI","India VIX":"^INDIAVIX","USD/INR":"INR=X","Brent crude":"BZ=F","Gold":"GC=F"}
    with st.spinner("Loading historical prices…"):d,err=batch(tuple([s]+list(factors.values())),"2y")
    if s not in d:st.warning("Company price history is unavailable.");return
    from forecast_engine import asof_series,logreturns
    price=d[s].Close;r=logreturns(price).rename("stock")
    xx={}
    for label,sym in factors.items():
        if sym in d:xx[label]=asof_series(logreturns(d[sym].Close),price.index,sym in md.DOMESTIC)
    if not xx:st.info("No economic series available.");return
    joined=pd.concat([r,pd.DataFrame(xx,index=price.index)],axis=1).dropna()
    if len(joined)<100:st.warning("Insufficient aligned daily observations.");return
    X=joined.drop(columns="stock")
    # Ridge with a small penalty on daily changes, centered for sensitivity.
    from sklearn.linear_model import Ridge
    model=Ridge(alpha=.001).fit(X,joined.stock)
    shocks=[]
    for i,k in enumerate(X.columns):
        shocks.append(st.slider(f"{k} change (%)",-20.,20.,0.,step=.5,key="shock_"+k)/100)
    shock=np.log1p(np.array(shocks));effect=float(np.dot(model.coef_,shock))
    a,b=st.columns(2);a.metric("Illustrative estimated move",pct(np.expm1(effect)))
    b.metric("Available latest close × estimated move",money(price.iloc[-1]*np.exp(effect)))
    st.caption(f"Regression uses {len(joined)} aligned daily observations. Other inputs held unchanged; coefficients and shocks are not causal, and extreme shocks may be outside historical experience.")
    table(pd.DataFrame({"Factor":X.columns,"Estimated sensitivity":model.coef_,"Illustrative contribution (%)":100*model.coef_*shock}).round(3))
    if err:st.caption("Unavailable factors are excluded, never assigned invented values.")

def compare():
    title("Peer comparison","Compare like with like.","See actual share prices, relative performance, financial characteristics and dated forecasts for multiple companies.")
    current=st.session_state.get("active_symbol","TCS.NS")
    options=list(md.UNIVERSE);default=[current] if current in options else ["TCS.NS"]
    default+= [s for s in ["INFY.NS","RELIANCE.NS"] if s not in default][:1]
    selected=st.multiselect("Select companies",options,default=default,max_selections=8,key="compare_symbols")
    raw=st.text_input("Add custom NSE tickers, separated by commas",placeholder="Optional",key="compare_custom")
    selected=list(dict.fromkeys(selected+[md.normalize_symbol(i) for i in raw.split(",") if i.strip()]))
    if len(selected)<2 or len(selected)>8:st.info("Choose between 2 and 8 companies.");return
    mode=st.radio("Compare",["Price performance","Financial metrics","Forecast estimates"],horizontal=True,key="compare_mode")
    if mode=="Forecast estimates":
        h=st.selectbox("Forecast period",list(HORIZON_NAMES),index=2,format_func=lambda h:HORIZON_NAMES[h],key="compare_forecast")
        rows=[]
        for s in selected:
            r=records_for(s).get(str(h))
            if r:rows.append({"Company":s,"Version":"V"+str(r["record_version"]),"As of":r["as_of"],"Start ₹":r["base_close"],"Median ₹":r["median"],"Low ₹":r["low"],"High ₹":r["high"],"Error %":r["metrics"]["test_mape_pct"]})
            else:rows.append({"Company":s,"As of":"Unavailable"})
        df=pd.DataFrame(rows)
        table(df.round(2));download_csv(df,"forecast_comparison.csv")
        st.caption("Estimates are dated snapshots, not live quotes. Different origins may not be directly comparable.")
    elif mode=="Financial metrics":
        with st.spinner("Loading company ratios…"):
            rows=[]
            for s in selected:
                i=infos(s)
                rows.append({"Company":s,"Market cap ₹ cr":num_na(i.get("marketCap"))/1e7,
                 "P/E":md.number(i.get("trailingPE")),"Forward P/E":md.number(i.get("forwardPE")),
                 "Price/book":md.number(i.get("priceToBook")),"ROE %":num_na(i.get("returnOnEquity"))*100,
                 "Margin %":num_na(i.get("profitMargins"))*100,
                 "Debt/equity %":md.number(i.get("debtToEquity"))})
        df=pd.DataFrame(rows);table(df.round(2));download_csv(df,"financial_comparison.csv")
        st.caption("Provider snapshots may use different reporting periods. Some metrics are unsuitable for banks.")
    else:
        a,b=st.columns([2,1])
        with a:p,i=period_picker("comparison_period")
        with b:measure=st.radio("Price scale",["Actual ₹ prices","Indexed returns (%)"],key="compare_measure")
        with st.spinner("Loading price histories…"):
            if i=="1d":d,errors=batch(tuple(selected),p)
            else:
                d={};errors={}
                for s in selected:
                    f,e=bars(s,p,i)
                    if f.empty:errors[s]=e
                    else:d[s]=f
        if not d:st.warning("No price data returned.");return
        if errors:st.warning("Unavailable: "+", ".join(errors))
        px=pd.concat({s:f.Close for s,f in d.items()},axis=1).sort_index()
        if measure=="Indexed returns (%)":
            # Common observed origin; no forced common start on actual price chart.
            common=px.dropna()
            if common.empty:st.warning("No common timestamp for indexed comparison.");return
            px=px.loc[common.index[0]:];values=100*(px/common.iloc[0]-1)
            st.caption(f"Indexed returns use the first common observation ({common.index[0]}). Actual prices remain a separate view.")
        else:values=px
        line({s:values[s] for s in values},"comparison_chart","Price (₹)" if measure.startswith("Actual") else "Return (%)",440)
        rows=[]
        for s,f in d.items():
            z=f.Close.dropna()
            rows.append({"Company":s,"First observed ₹":z.iloc[0],"Last observed ₹":z.iloc[-1],"Period return %":100*(z.iloc[-1]/z.iloc[0]-1),"Last observation":str(z.index[-1])})
        df=pd.DataFrame(rows);table(df.round(2));download_csv(px,"comparison_prices.csv")
        st.caption("Each price return in the table uses that company's own available range. No invented or forward-filled prices.")

def portfolio():
    title("Portfolio analysis","See the whole picture.","Evaluate the historical performance, volatility and diversification of a hypothetical equity portfolio.")
    selected=st.multiselect("Portfolio holdings",list(md.UNIVERSE),default=["TCS.NS","HDFCBANK.NS","RELIANCE.NS"],max_selections=8,key="portfolio_symbols")
    custom=st.text_input("Optional custom NSE tickers (comma separated)",key="portfolio_custom")
    selected=list(dict.fromkeys(selected+[md.normalize_symbol(x) for x in custom.split(",") if x.strip()]))
    if not selected or len(selected)>8:st.info("Choose one to eight stocks.");return
    a,b,c=st.columns(3)
    with a:period=st.selectbox("Historical period",["1y","2y","5y"],index=1)
    with b:capital=st.number_input("Starting portfolio value (₹)",min_value=1000.,value=100000.,step=1000.)
    with c:rf=st.number_input("Annual risk-free rate assumption (%)",min_value=0.,max_value=25.,value=6.)/100
    section("Allocations","Enter weights. They are normalised to total 100%; a zero weight excludes a holding.")
    cols=st.columns(min(4,len(selected)));weights=[]
    for j,s in enumerate(selected):
        with cols[j%len(cols)]:weights.append(st.number_input(s.removesuffix(".NS"),0.,100.,100./len(selected),step=1.,key="weight_"+s))
    if sum(weights)<=0:st.warning("Enter at least one nonzero weight.");return
    w=pd.Series(weights,index=selected);w=w[w>0];w=w/w.sum()
    with st.spinner("Loading dividend-adjusted price history…"):d,err=batch(tuple(w.index),period)
    missing=[s for s in w.index if s not in d]
    if missing:st.warning("Cannot evaluate the complete portfolio. Missing holdings: "+", ".join(missing));return
    if any("Adj Close" not in d[s] for s in w.index):
        st.warning("Dividend-adjusted prices are incomplete. Portfolio return analysis is unavailable.");return
    px=pd.concat({s:d[s]["Adj Close"] for s in w.index},axis=1).dropna()
    if len(px)<60:st.warning("Insufficient aligned observations for portfolio risk analysis.");return
    ret=px.pct_change().dropna();daily=ret.mul(w,axis=1).sum(axis=1)
    wealth=(1+daily).cumprod();draw=wealth/wealth.cummax().clip(lower=1.0)-1
    ann=float(wealth.iloc[-1]**(252/len(daily))-1);vol=float(daily.std()*np.sqrt(252))
    sharpe=(daily.mean()*252-rf)/vol if vol>0 else None
    a,b,c,dcol=st.columns(4);a.metric("Annualised return",pct(ann));b.metric("Annualised volatility",pct(vol));c.metric("Maximum drawdown",pct(draw.min()));dcol.metric("Sharpe ratio",val(sharpe))
    st.caption(f"{len(daily)} common daily observations · historical hypothetical daily rebalancing, dividends reflected through adjusted close, no trading costs or taxes.")
    left,right=st.columns([2,1])
    with left:line({"Portfolio":wealth*capital},"wealth","Hypothetical value (₹)",355)
    with right:
        fig=go.Figure(go.Pie(labels=w.index,values=w.values,hole=.72,marker=dict(colors=PALETTE)))
        chart(fig,"allocations",355);st.caption("Target weights")
    section("Portfolio risk")
    a,b,c=st.columns(3)
    a.metric("Ending value",money(capital*wealth.iloc[-1]))
    b.metric("Historical daily 95% loss quantile",pct(max(0,-daily.quantile(.05))))
    downside=np.sqrt(np.mean(np.minimum(daily-rf/252,0)**2))*np.sqrt(252)
    c.metric("Sortino ratio",val((daily.mean()*252-rf)/downside if downside>0 else None))
    fig=go.Figure(go.Heatmap(z=ret.corr().values,x=list(ret.columns),y=list(ret.columns),zmin=-1,zmax=1,
                              colorscale=[[0,"#b27b78"],[.5,"#f5f5ef"],[1,"#25483c"]],text=ret.corr().round(2).values,texttemplate="%{text}"))
    section("Correlation between holdings");chart(fig,"portfolio_correlation",350)
    line({"Drawdown":draw*100},"drawdown","Drawdown (%)",260)
    download_csv(pd.DataFrame({"daily_return":daily,"wealth":wealth*capital,"drawdown":draw}),"portfolio_history.csv")

ROUTES={"Market":market,"Company":company,"Forecasts":forecasts,"Compare":compare,"Portfolio":portfolio}
ROUTES[st.session_state.page]()
st.markdown("<div class='rule'></div><div class='mini'>EQUITAS · Created by Drishti Poddar · Independent research and education. Market data may be delayed. Forecasts and valuations are uncertain estimates, not investment instructions.</div>",unsafe_allow_html=True)
