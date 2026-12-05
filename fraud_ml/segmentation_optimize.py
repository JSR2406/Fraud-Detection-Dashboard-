"""Reproducible RFM KMeans selection and aggregate segment profiles."""
import argparse,json
from pathlib import Path
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score,davies_bouldin_score
from fraud_ml.customer_intelligence import segment
from fraud_ml.retail_experiment import adapt

def optimize(rows,cutoff):
    r=segment(rows,cutoff,2); x=StandardScaler().fit_transform(r[['recency','frequency','monetary']]); scores=[]; models={}
    for k in range(2,min(9,len(r))):
        labels=KMeans(n_clusters=k,n_init=10,random_state=42).fit_predict(x)
        if len(set(labels))!=k: continue
        scores.append({'k':k,'silhouette':float(silhouette_score(x,labels,sample_size=min(2000,len(r)),random_state=42)),'davies_bouldin':float(davies_bouldin_score(x,labels))}); models[k]=labels
    if not scores: raise ValueError('No valid clustering')
    best=max(scores,key=lambda v:v['silhouette']); r['cluster']=models[best['k']]
    profiles=r.groupby('cluster').agg(customers=('recency','size'),median_recency=('recency','median'),median_frequency=('frequency','median'),median_monetary=('monetary','median')).reset_index()
    return {'customers':len(r),'cutoff':cutoff,'selection':best,'candidates':scores,'profiles':profiles.to_dict('records')}
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('workbook'); p.add_argument('--cutoff',required=True); p.add_argument('--output',type=Path,required=True); a=p.parse_args(); report=optimize(adapt(pd.read_excel(a.workbook)),a.cutoff); a.output.parent.mkdir(parents=True,exist_ok=True); a.output.write_text(json.dumps(report,indent=2))
