import pandas as pd
from fraud_ml.segmentation_algorithms import compare_algorithms

def test_algorithms():
    rows=pd.DataFrame({'customer':list('abcdefgh'),'order':range(8),'date':['2026-01-01']*8,'amount':[10,11,12,13,100,110,120,130]})
    result=compare_algorithms(rows,'2026-02-01',k=2,eps=0.6,min_samples=2)
    assert set(result)=={'kmeans','gmm','dbscan'}
    assert result['kmeans']['clusters']==2
    assert result['gmm']['clusters']==2
    assert 0<=result['dbscan']['noise_fraction']<=1
    assert result['dbscan']['seed_stability_ari'] is None
