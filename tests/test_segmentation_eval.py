import pandas as pd
from fraud_ml.segmentation_eval import compare_clusters

def test_compare():
    rows=pd.DataFrame({'customer':list('abcdef'),'order':range(6),'date':['2026-01-01']*6,'amount':[10,11,12,100,110,120]})
    result=compare_clusters(rows,'2026-02-01',(2,3))
    assert len(result)==2
    assert result[0]['silhouette']>=result[1]['silhouette']
    assert all(r['customers']==6 for r in result)
