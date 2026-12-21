"""Offline deterministic tests; generated data is ONLY a test fixture."""
import unittest
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from forecast_engine import asof_series,make_features,train_horizon
from market_data import clean_bars

def fixture(n=3300):
    rng=np.random.default_rng(9)
    dates=pd.bdate_range("2011-01-03",periods=n)
    ret=rng.normal(.00015,.013,n)
    close=100*np.exp(np.cumsum(ret))
    b=pd.DataFrame({"Close":close,"Adj Close":close,"Open":close*.997,
      "High":close*1.01,"Low":close*.99,"Volume":rng.integers(10000,100000,n)},index=dates)
    return b

class TestEngine(unittest.TestCase):
    def test_external_data_lag(self):
        i=pd.to_datetime(["2020-01-06","2020-01-07","2020-01-14"])
        v=pd.Series([2,3],index=pd.to_datetime(["2020-01-03","2020-01-06"]))
        got=asof_series(v,i,False)
        self.assertEqual(got.iloc[0],2)
        self.assertEqual(got.iloc[1],3)
        self.assertTrue(np.isnan(got.iloc[2]))
    def test_future_features_unchanged(self):
        bars=fixture()
        factors={"^NSEI":bars.copy(),"^GSPC":bars.copy()}
        x,_=make_features(bars,factors,"^NSEI")
        changed=bars.copy();changed.iloc[-20:,0:5]*=2
        y,_=make_features(changed,factors,"^NSEI")
        pd.testing.assert_frame_equal(x.iloc[:-20],y.iloc[:-20])
    def test_horizons_purged_and_ranges_ordered(self):
        bars=fixture();x,c=make_features(bars,{"^NSEI":bars},"^NSEI")
        for h in (1,21,252):
            rec,bt=train_horizon(x,c,h)
            self.assertLessEqual(rec["low"],rec["low_50"])
            self.assertLessEqual(rec["low_50"],rec["median"])
            self.assertLessEqual(rec["median"],rec["high_50"])
            self.assertLessEqual(rec["high_50"],rec["high"])
            self.assertTrue((bt.target_date>bt.origin).all())
            self.assertTrue(np.isfinite(bt[["actual","forecast","low","high"]]).all().all())
            self.assertLessEqual(rec["metrics"]["nonoverlap_test_origins"],rec["metrics"]["test_origins"])
    def test_no_missing_data_fabrication(self):
        self.assertTrue(clean_bars(pd.DataFrame()).empty)
        b=fixture(5);b.iloc[2,0]=np.nan
        self.assertEqual(len(clean_bars(b)),4)

if __name__=="__main__":unittest.main()
