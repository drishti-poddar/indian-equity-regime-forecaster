"""Offline UI smoke tests. Test data never ships as production market data."""
import sys
from pathlib import Path
import unittest
from unittest.mock import patch
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from streamlit.testing.v1 import AppTest
from test_engine import fixture
import market_data as md

class FakeTicker:
    def __init__(self,s):
        self.info={"longName":"Test fixture company","sector":"Technology","marketCap":1e11,"trailingPE":20,
        "forwardPE":18,"returnOnEquity":.15,"profitMargins":.20,"sharesOutstanding":1e8}
        self.dividends=pd.Series([1.,1.2],index=pd.to_datetime(["2023-01-01","2024-01-01"]))
def fake_history(*a,**k):return fixture(400),None
def fake_batch(symbols,*a,**k):return {s:fixture(400) for s in symbols},{}
def fake_fund(s):
    cols=pd.to_datetime(["2024-03-31","2023-03-31"])
    inc=pd.DataFrame([[1e10,9e9],[2e9,1.9e9],[1e9,.9e9],[1e8,1e8]],index=["Total Revenue","EBITDA","Net Income","Interest Expense"],columns=cols)
    bs=pd.DataFrame([[2e10,1.9e10],[7e9,6e9],[2e9,1e9]],index=["Total Assets","Total Debt","Cash And Cash Equivalents"],columns=cols)
    cf=pd.DataFrame([[2e9,1e9],[-4e8,-3e8]],index=["Operating Cash Flow","Capital Expenditure"],columns=cols)
    return {"info":FakeTicker(s).info,"income":inc,"balance":bs,"cashflow":cf,
      "quarterly_income":inc,"quarterly_balance":bs,"quarterly_cashflow":cf},[]

class TestApp(unittest.TestCase):
    def test_routes_and_research_sections(self):
        with patch.object(md,"history",fake_history),patch.object(md,"batch_history",fake_batch),patch.object(md,"fundamentals",fake_fund),patch.object(md,"statement",lambda s,k:(fake_fund(s)[0][k],None)),patch.object(md,"news",lambda x:([],None)),patch("yfinance.Ticker",FakeTicker):
            a=AppTest.from_file(str(ROOT/"app.py"),default_timeout=35).run()
            self.assertFalse(a.exception, str(a.exception))
            for page in ["Company","Forecasts","Compare","Portfolio","Market"]:
                a.radio(key="page").set_value(page).run()
                self.assertFalse(a.exception, f"{page}: {a.exception}")
                if page=="Market":
                    a.radio(key="market_mode").set_value("Macro indicators").run()
                    self.assertFalse(a.exception)
                    a.radio(key="market_mode").set_value("Stock screener").run()
                    a.button(key="screen_run").click().run()
                    self.assertFalse(a.exception)
                    a.radio(key="market_mode").set_value("Sector performance").run()
                    self.assertFalse(a.exception)
                if page=="Company":
                    for mode in ["Financial statements","Valuation","News","Price & overview"]:
                        a.radio(key="company_mode").set_value(mode).run()
                        self.assertFalse(a.exception, f"{mode}: {a.exception}")
                if page=="Forecasts":
                    for mode in ["Economic scenarios","Model evidence","Price estimates"]:
                        a.radio(key="forecast_mode").set_value(mode).run()
                        self.assertFalse(a.exception, f"{mode}: {a.exception}")
                if page=="Compare":
                    for mode in ["Financial metrics","Forecast estimates","Price performance"]:
                        a.radio(key="compare_mode").set_value(mode).run()
                        self.assertFalse(a.exception, f"{mode}: {a.exception}")
if __name__=="__main__":unittest.main()
