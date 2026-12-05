import pandas as pd
from fraud_ml.customer_intelligence import segment
def test_cutoff():
    df=pd.DataFrame({"customer":["a","b","c","a"],"order":[1,2,3,4],"date":["2026-01-01","2026-01-02","2026-01-03","2027-01-01"],"amount":[10,20,30,999]})
    r=segment(df,"2026-02-01",2)
    assert r.loc["a","monetary"]==10
    assert len(r)==3
