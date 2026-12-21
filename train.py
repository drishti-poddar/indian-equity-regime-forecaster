"""Download real historical market data, train and export the V3 artifact.
Usage: python train.py [--start 2010-01-01] [--symbols TCS.NS INFY.NS]
No fallback demo prices are ever passed to training.
"""
import argparse,json,os,sys,time,hashlib
from pathlib import Path
from datetime import datetime,timezone
import pandas as pd
from market_data import ROOT,UNIVERSE,FACTORS,batch_history,normalize_symbol
from forecast_engine import HORIZONS,make_features,train_horizon

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--start",default="2010-01-01")
    p.add_argument("--symbols",nargs="+")
    p.add_argument("--extra",help="Optional publication-dated numeric CSV: ticker,available_at,fields...")
    p.add_argument("--out",default=str(ROOT/"training_output"))
    p.add_argument("--resume",action="store_true",help="Keep existing results and train missing stock/horizon combinations")
    p.add_argument("--pause",type=float,default=2.,help="Seconds between provider batches")
    p.add_argument("--horizons",type=int,nargs="+",default=list(HORIZONS),choices=HORIZONS)
    args=p.parse_args()
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    symbols=list(dict.fromkeys(normalize_symbol(x) for x in args.symbols)) if args.symbols else list(UNIVERSE)
    benchmark={s:UNIVERSE.get(s,{}).get("benchmark","^NSEI") for s in symbols}
    requested=list(dict.fromkeys(list(FACTORS.values())+list(benchmark.values())))
    extras=None
    extra_hash=hashlib.sha256(Path(args.extra).read_bytes()).hexdigest() if args.extra else None
    if args.extra:
        extras=pd.read_csv(args.extra)
        if not {"ticker","available_at"}.issubset(extras): raise ValueError("extra CSV needs ticker and available_at")
        extras["ticker"]=extras.ticker.astype(str).map(normalize_symbol)
        extras["available_at"]=pd.to_datetime(extras.available_at,utc=True,errors="raise").dt.tz_convert("Asia/Kolkata").dt.tz_localize(None).dt.normalize()
        extras=extras.sort_values("available_at")
    existing={}
    old_path=out/"forecast_v3.json"
    if args.resume and old_path.exists():
        existing=json.loads(old_path.read_text())
        if existing.get("schema_version")!=3 or existing.get("history_start")!=args.start or existing.get("optional_publication_data")!=bool(args.extra) or existing.get("optional_publication_hash")!=extra_hash:
            raise ValueError("Existing artifact has different training settings. Use a new output folder.")
    records=existing.get("records",{})
    missing_symbols=[s for s in symbols if any(str(h) not in records.get(s,{}) for h in args.horizons)]
    if not missing_symbols:
        print("All requested combinations already exist. Use a new output folder for a fresh run.");return 0
    print("Downloading historical factors and stock prices...",flush=True)
    # Cache raw series for the day, so resume does not re-request good data.
    cache=out/"raw_cache"/pd.Timestamp.now(tz="Asia/Kolkata").strftime("%Y%m%d")
    cache.mkdir(parents=True,exist_ok=True)
    def cache_path(s):return cache/(hashlib.sha256((args.start+"|"+s).encode()).hexdigest()+".csv")
    data={}
    to_fetch=[]
    for s in list(dict.fromkeys(requested+missing_symbols)):
        cp=cache_path(s)
        if cp.exists():
            f=pd.read_csv(cp,index_col=0,parse_dates=True)
            if not f.empty and "Close" in f: data[s]=f;continue
        to_fetch.append(s)
    new,errors=batch_history(to_fetch,start=args.start,completed=True,pause=args.pause,chunk_size=7)
    data.update(new)
    for s,f in new.items():f.to_csv(cache_path(s))
    factors={s:data[s] for s in requested if s in data}
    failures=[{"ticker":s,"horizon":"","reason":err} for s,err in errors.items()]
    def prior(name):
        file=out/name
        if args.resume and file.exists() and file.stat().st_size>3:
            try:return pd.read_csv(file)
            except pd.errors.EmptyDataError:pass
        return pd.DataFrame()
    rows=prior("forecast_validation_summary.csv").to_dict("records")
    prior_bt=prior("forecast_backtest_details.csv")
    backtests=[prior_bt] if not prior_bt.empty else []
    coverage=prior("feature_coverage.csv").to_dict("records")
    print(f"Available: {len(data)} / {len(set(requested+symbols))} series",flush=True)
    if "^NSEI" not in factors: print("Warning: market benchmark unavailable; training will disclose missing factor.",flush=True)
    for i,s in enumerate(missing_symbols,1):
        print(f"[{i}/{len(missing_symbols)}] {s}",flush=True)
        if s not in data: continue
        extra=None
        if extras is not None:
            scopes=[]
            for sym,prefix in (("ALL.NS","market_"),(s,"stock_")):
                scoped=extras[extras.ticker==sym].drop(columns="ticker").set_index("available_at")
                scoped=scoped.groupby(level=0).last().add_prefix(prefix)
                if not scoped.empty: scopes.append(scoped)
            if scopes: extra=pd.concat(scopes,axis=1).sort_index()
        # Market-wide series plus this company's sector benchmark, not every other sector.
        local_factors={k:v for k,v in factors.items() if k in FACTORS.values() or k==benchmark[s]}
        try: x,close=make_features(data[s],local_factors,benchmark[s],extra)
        except Exception as e:
            failures.append({"ticker":s,"horizon":"","reason":str(e)});continue
        for h in args.horizons:
            if str(h) in records.get(s,{}):continue
            try:
                rec,bt=train_horizon(x,close,h)
                records.setdefault(s,{})[str(h)]=rec
                row={"ticker":s,"horizon":h,**rec["metrics"],"as_of":rec["as_of"],"feature_count":rec["feature_count"]}
                rows.append(row);bt.insert(0,"horizon",h);bt.insert(0,"ticker",s);backtests.append(bt)
                coverage.append({"ticker":s,"horizon":h,"selected_features":";".join(rec["features"]),
                    "latest_available_pct":rec["current_feature_availability"]})
            except Exception as e:
                failures.append({"ticker":s,"horizon":h,"reason":f"{type(e).__name__}: {e}"})
    # Preserve active missing combinations, not resolved failures from previous runs.
    current_fail=[f for f in failures if not (f["ticker"] in records and f["horizon"]!="" and str(f["horizon"]) in records[f["ticker"]])]
    for s in symbols:
        if s not in records and not any(f["ticker"]==s for f in current_fail):
            current_fail.append({"ticker":s,"horizon":"","reason":"No trained forecast available"})
    pd.DataFrame(current_fail,columns=["ticker","horizon","reason"]).to_csv(out/"forecast_training_failures.csv",index=False)
    pd.DataFrame(rows).to_csv(out/"forecast_validation_summary.csv",index=False)
    pd.DataFrame(coverage).to_csv(out/"feature_coverage.csv",index=False)
    if backtests: pd.concat(backtests,ignore_index=True).to_csv(out/"forecast_backtest_details.csv",index=False)
    snap=prior("market_snapshot.csv")
    snapshots=[snap] if not snap.empty else []
    for sym,frame in factors.items():
        part=frame[["Close"]].dropna().tail(270).rename_axis("date").reset_index()
        part["date"]=pd.to_datetime(part["date"]).dt.strftime("%Y-%m-%d")
        part["symbol"]=sym
        snapshots.append(part)
    if snapshots:
        pd.concat(snapshots,ignore_index=True).drop_duplicates(["symbol","date"],keep="last").sort_values("date").groupby("symbol",group_keys=False).tail(270).sort_values(["symbol","date"]).to_csv(out/"market_snapshot.csv",index=False)
    if not records:
        print("No usable forecasts. Existing deployed files remain untouched.",file=sys.stderr);return 1
    bundle={"schema_version":3,"generated_at":datetime.now(timezone.utc).isoformat(),
        "history_start":args.start,"price_basis":"Yahoo Finance split-adjusted Close; dividends excluded from price target",
        "evaluation":"Retrospective chronological selection, range calibration, final test; not a fresh prospective holdout after V2 research",
        "factor_requested":requested,"factor_available":sorted(set(factors)|set(existing.get("factor_available",[]))),
        "factor_missing":[s for s in requested if s not in factors and s not in existing.get("factor_available",[])],
        "optional_publication_data":bool(args.extra),"optional_publication_hash":extra_hash,"requested_stocks":len(symbols),
        "requested_horizons":args.horizons,"records":records}
    path=out/"forecast_v3.json";temp=path.with_suffix(".tmp")
    temp.write_text(json.dumps(bundle,indent=2,allow_nan=False),encoding="utf-8");os.replace(temp,path)
    print(f"Completed {len(rows)} combinations across {len(records)} stocks. Results saved to {out}",flush=True)
    print(pd.DataFrame(rows).groupby("horizon")[["test_mape_pct","flat_mape_pct","coverage_pct"]].mean().round(2).to_string())
    return 0
if __name__=="__main__": sys.exit(main())
