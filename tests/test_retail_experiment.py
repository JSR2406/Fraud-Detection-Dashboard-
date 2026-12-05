import pandas as pd
from fraud_ml.retail_experiment import adapt

def test_retail_adapter():
    df=pd.DataFrame({'CustomerID':[1,1,2,3],'InvoiceNo':['1','C2','3','4'],'InvoiceDate':['2025-01-01']*4,'Quantity':[2,1,-1,1],'UnitPrice':[5,5,5,0]})
    result=adapt(df)
    assert len(result)==1 and result.iloc[0]['amount']==10
