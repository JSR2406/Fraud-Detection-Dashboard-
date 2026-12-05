"""Train a reproducible customer segmentation pipeline and export aggregate profiles."""
import argparse,json
from pathlib import Path
import joblib
import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer,StandardScaler
from sklearn.cluster import KMeans
from fraud_ml.customer_intelligence import segment
from fraud_ml.retail_experiment import adapt

FEATURES=['recency','frequency','monetary']
def fit_model(rows,cutoff,k=2):
    r=segment(rows,cutoff,k)
    model=Pipeline([('log',FunctionTransformer(np.log1p)),('scale',StandardScaler()),('cluster',KMeans(n_clusters=k,n_init=10,random_state=42))])
    r['cluster']=model.fit_predict(r[FEATURES])
    profiles=r.groupby('cluster').agg(customers=('recency','size'),median_recency=('recency','median'),median_frequency=('frequency','median'),median_monetary=('monetary','median')).reset_index()
    return model,profiles.to_dict('records')

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('workbook'); p.add_argument('--cutoff',required=True); p.add_argument('--output',type=Path,required=True); a=p.parse_args()
    model,profiles=fit_model(adapt(pd.read_excel(a.workbook)),a.cutoff)
    a.output.mkdir(parents=True,exist_ok=True)
    joblib.dump(model,a.output/'customer_segmentation.joblib')
    (a.output/'customer_profiles.json').write_text(json.dumps({'cutoff':a.cutoff,'features':FEATURES,'profiles':profiles},indent=2))
