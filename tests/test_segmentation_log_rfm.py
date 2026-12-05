import pandas as pd
from fraud_ml.segmentation_log_rfm import evaluate

def test_log_rfm_diagnostics():
    rows=[]
    for i in range(24):
        for j in range(1+i//8):
            rows.append(dict(customer=i,order=f'{i}-{j}',date=f'2011-11-{1+i%8:02d}',amount=float(10**(1+i//8)+i)))
    report=evaluate(pd.DataFrame(rows),'2011-12-10')
    assert report['customers']==24
    assert report['candidates']
    for c in report['candidates']:
        assert sum(c['counts'])==24
        assert -1<=c['mean_seed_ari']<=1
        assert 0<c['min_cluster_fraction']<=1
    if report['selection']:
        assert report['selection']['min_cluster_fraction']>=.05
        assert report['selection']['mean_seed_ari']>=.8
