"""EQUITAS V3: chronological, label-purged, horizon-specific endpoint forecasts.

This module never downloads data and never generates artificial market history.
Supply real provider data or explicit test fixtures. A retrospective evaluation
is not a guarantee or a new independent test of design decisions.
"""
import math
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.pipeline import make_pipeline
from market_data import DOMESTIC

HORIZONS=(1,5,21,63,126,252)
MODELS=("Unchanged price","Shrunk trend","Ridge","Gradient boosting")
MIN_TRAIN=500

def logreturns(s):
    return np.log(s.where(s>0)).diff()

def ewm_vol(r):
    return r.ewm(span=30,min_periods=20).std().clip(lower=.001)

def asof_series(series,index,same_day=False):
    """For non-Indian markets, only use a strictly earlier calendar date.
    Do not forward-fill stale observations beyond seven calendar days."""
    x=series.dropna().sort_index()
    if x.empty: return pd.Series(np.nan,index=index)
    a=pd.DataFrame({"date":index})
    b=pd.DataFrame({"source_date":x.index,"value":x.values}).sort_values("source_date")
    m=pd.merge_asof(a,b,left_on="date",right_on="source_date",
                    allow_exact_matches=same_day,tolerance=pd.Timedelta(days=7))
    return pd.Series(m.value.to_numpy(),index=index)

def make_features(bars,factors,benchmark,extra=None):
    close=bars.Close.sort_index().astype(float)
    adj=bars.get("Adj Close",close).reindex(close.index)
    adj=adj.where(adj>0).fillna(close)
    r=logreturns(adj)
    x=pd.DataFrame(index=close.index)
    for k in (1,5,10,21,63,126,252):
        x[f"momentum_{k}"]=np.log(adj/adj.shift(k))
    for k in (5,21,63,126):
        x[f"vol_{k}"]=r.rolling(k).std()
        x[f"trend_{k}"]=np.log(adj/adj.rolling(k).mean())
        x[f"drawdown_{k}"]=adj/adj.rolling(k).max()-1
    x["ewma_vol"]=ewm_vol(r)
    # Volatility state is measured from past information only.
    x["stress_ratio"]=x.ewma_vol/x.ewma_vol.rolling(252,min_periods=126).median()
    delta=adj.diff()
    up=delta.clip(lower=0).ewm(alpha=1/14,min_periods=14,adjust=False).mean()
    down=(-delta.clip(upper=0)).ewm(alpha=1/14,min_periods=14,adjust=False).mean()
    x["rsi14"]=100-100/(1+up/down.replace(0,np.nan))
    if "Volume" in bars:
        v=bars.Volume.where(bars.Volume>0)
        x["volume_surge"]=np.log(v.rolling(5).mean()/v.rolling(60).mean())
        x["volume_change"]=np.log(v/v.shift(1))
    if {"High","Low","Open"}.issubset(bars.columns):
        x["intraday_range"]=(bars.High-bars.Low)/close
        x["overnight_gap"]=np.log(bars.Open/close.shift(1))
    for sym, frame in factors.items():
        if frame.empty or "Close" not in frame: continue
        z=frame.Close
        # Changes in yields are percentage-point changes; prices use returns.
        change=z.diff() if sym=="^TNX" else logreturns(z)
        prefix="factor_"+sym.replace("^","").replace("=","").replace("-","").replace(".","")
        same=sym in DOMESTIC
        x[prefix+"_1"]=asof_series(change,close.index,same)
        x[prefix+"_5"]=asof_series(change.rolling(5).sum(),close.index,same)
        x[prefix+"_21"]=asof_series(change.rolling(21).sum(),close.index,same)
        if sym in ("^INDIAVIX","^TNX"):
            x[prefix+"_level"]=asof_series(z,close.index,same)
        if sym in ("^NSEI",benchmark):
            aligned=x[prefix+"_1"]
            x[prefix+"_beta"]=r.rolling(63,min_periods=40).cov(aligned)/aligned.rolling(63,min_periods=40).var()
            x[prefix+"_relative"]=x.momentum_21-x[prefix+"_21"]
    # Optional data must be publication-timestamped by the user. Only prior
    # calendar dates are accepted to protect against post-close announcements.
    if extra is not None and not extra.empty:
        e=extra.copy().sort_index()
        for col in e.select_dtypes(include="number").columns:
            vals=e[col].dropna()
            if len(vals):
                left=pd.DataFrame({"date":close.index})
                right=pd.DataFrame({"available":vals.index,"value":vals.values})
                m=pd.merge_asof(left,right,left_on="date",right_on="available",
                                allow_exact_matches=False,tolerance=pd.Timedelta(days=120))
                x["published_"+col]=m.value.to_numpy()
    return x.replace([np.inf,-np.inf],np.nan),close

def candidates():
    return {"Ridge": lambda: make_pipeline(SimpleImputer(strategy="median",add_indicator=True),
                    StandardScaler(),Ridge(alpha=40)),
            "Gradient boosting":lambda: HistGradientBoostingRegressor(max_iter=60,
                    max_leaf_nodes=9,min_samples_leaf=35,l2_regularization=3,
                    learning_rate=.055,random_state=42,early_stopping=False)}

def predict(name,x,y,train_idx,query_idx,horizon):
    if name=="Unchanged price": return np.zeros(len(query_idx))
    if name=="Shrunk trend":
        return (x.loc[query_idx,"momentum_126"].fillna(0).to_numpy()*horizon/126*.15)
    model=candidates()[name]()
    model.fit(x.loc[train_idx],y.loc[train_idx])
    return model.predict(x.loc[query_idx])

def error_pct(pred,y):
    # y is a future log price return. MAPE on actual future price,
    # not on returns, comparing predicted and realized endpoint.
    return np.abs(np.expm1(np.clip(pred-y,-25,25)))*100

def metrics(pred,y,lo,hi,start,h):
    err=error_pct(pred,y)
    actual=start*np.exp(y); predicted=start*np.exp(pred)
    low=start*np.exp(lo); high=start*np.exp(hi)
    coverage=np.mean((actual>=low)&(actual<=high))*100
    interval=(high-low)+2/.20*(np.maximum(low-actual,0)+np.maximum(actual-high,0))
    direction=(float(np.mean(np.sign(pred)==np.sign(y))*100)
               if np.any(np.abs(pred)>1e-12) else None)
    return dict(test_mape_pct=float(err.mean()),flat_mape_pct=float(error_pct(np.zeros(len(y)),y).mean()),
                mae_inr=float(np.abs(predicted-actual).mean()),
                rmse_inr=float(np.sqrt(np.mean((predicted-actual)**2))),
                direction_accuracy_pct=direction,coverage_pct=float(coverage),
                interval_width_pct=float(np.mean((high-low)/start)*100),
                interval_score_inr=float(interval.mean()))

def quantile_radius(residuals,level):
    a=np.sort(np.abs(np.asarray(residuals)))
    return float(a[min(len(a)-1,math.ceil((len(a)+1)*level)-1)])

def nonoverlap_count(origins,ends):
    n=0; last=pd.Timestamp.min
    for t in origins:
        if t>last: n+=1; last=ends.loc[t]
    return n

def train_horizon(features,close,horizon):
    idx=close.index; h=int(horizon)
    y=np.log(close.shift(-h)/close)
    ends=pd.Series(idx,index=idx).shift(-h)
    vol=features.ewma_vol*np.sqrt(h)
    # Keep all samples on actual trading dates, with a long feature warmup.
    eligible=idx[(features.momentum_252.notna() & vol.notna() & y.notna()).to_numpy()]
    if len(eligible)<MIN_TRAIN+3*h+220: raise ValueError("insufficient usable history after horizon purge")
    n=len(eligible)
    cuts=[eligible[int(.48*n)],eligible[int(.65*n)],eligible[int(.81*n)]]
    start_sel,start_cal,start_test=cuts
    # Feature eligibility is determined from training data only, not later periods.
    first=eligible[ends.loc[eligible]<start_sel]
    if len(first)<MIN_TRAIN: raise ValueError("insufficient initial training observations")
    usable=features.loc[first].notna().mean()
    cols=usable[usable>=.65].index.tolist()
    if "momentum_126" not in cols: raise ValueError("momentum unavailable")
    x=features[cols]
    stride=max(1,min(21,h//4))
    def block(a,b):
        z=eligible[(eligible>=a)&(eligible<b)&(ends.loc[eligible]<b)]
        return z[::stride]
    selection=block(start_sel,start_cal)
    calibration=block(start_cal,start_test)
    test=eligible[eligible>=start_test][::stride]
    if min(len(selection),len(calibration),len(test))<8:
        raise ValueError("insufficient purged selection/calibration/test observations")
    def fit_before(q):
        train=eligible[ends.loc[eligible]<q[0]]
        if len(train)<MIN_TRAIN: raise ValueError("insufficient purged training")
        return train
    # Two successive blocks in model selection; retrain at each boundary.
    select_scores={m:[] for m in MODELS}
    for q in np.array_split(selection,2):
        q=pd.DatetimeIndex(q)
        tr=fit_before(q)
        for m in MODELS:
            pred=predict(m,x,y,tr,q,h)
            if not np.isfinite(pred).all(): raise ValueError("nonfinite predictions")
            select_scores[m].extend(error_pct(pred,y.loc[q].to_numpy()).tolist())
    sel={m:float(np.mean(v)) for m,v in select_scores.items()}
    best=min(sel,key=sel.get)
    # Simplicity gate: require >=2% validation error improvement.
    chosen=best if sel[best]<.98*sel["Unchanged price"] else "Unchanged price"
    # Freeze choice before calibration and evaluation.
    cp=predict(chosen,x,y,fit_before(calibration),calibration,h)
    residual=(y.loc[calibration].to_numpy()-cp)/vol.loc[calibration].to_numpy()
    q50,q80=quantile_radius(residual,.50),quantile_radius(residual,.80)
    p=predict(chosen,x,y,fit_before(test),test,h)
    widths=q80*vol.loc[test].to_numpy()
    m=metrics(p,y.loc[test].to_numpy(),p-widths,p+widths,close.loc[test].to_numpy(),h)
    m.update(model=chosen,selection_mape_pct=sel[chosen],selection_flat_mape_pct=sel["Unchanged price"],
          candidate_selection_mape_pct=sel,test_origins=len(test),
          nonoverlap_test_origins=nonoverlap_count(test,ends),selection_origins=len(selection),
          calibration_origins=len(calibration),test_start=str(test[0].date()),
          test_end=str(ends.loc[test[-1]].date()),coverage_50_pct=float(np.mean(
          np.abs(y.loc[test].to_numpy()-p)<=q50*vol.loc[test].to_numpy())*100))
    # Refit only after the retrospective score has been fixed. Labels must be
    # realized on or before the newest known completed daily close.
    latest=idx[-1]; q=pd.DatetimeIndex([latest])
    if not np.isfinite(vol.loc[latest]): raise ValueError("no usable current volatility")
    train=eligible[ends.loc[eligible]<=latest]
    final=float(predict(chosen,x,y,train,q,h)[0])
    spot=float(close.loc[latest]); scale=float(vol.loc[latest])
    exp=lambda z:float(spot*np.exp(np.clip(z,-25,25)))
    rec=dict(as_of=str(latest.date()),base_close=spot,median=exp(final),
             low=exp(final-q80*scale),high=exp(final+q80*scale),
             low_50=exp(final-q50*scale),high_50=exp(final+q50*scale),
             feature_count=len(cols),features=cols,
             current_feature_availability=float(x.loc[latest].notna().mean()*100),
             metrics=m)
    bt=pd.DataFrame({"origin":test,"target_date":ends.loc[test].values,
      "actual":close.loc[test].values*np.exp(y.loc[test].values),
      "forecast":close.loc[test].values*np.exp(p),
      "baseline":close.loc[test].values,
      "low":close.loc[test].values*np.exp(p-widths),
      "high":close.loc[test].values*np.exp(p+widths)})
    return rec,bt
