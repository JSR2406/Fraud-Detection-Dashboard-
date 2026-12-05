"""Compare log-RFM clusters with explicit balance and seed-stability diagnostics."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, adjusted_rand_score, davies_bouldin_score
from fraud_ml.customer_intelligence import segment
from fraud_ml.retail_experiment import adapt

def evaluate(rows,cutoff):
    r=segment(rows,cutoff,2)
    x=StandardScaler().fit_transform(np.log1p(r[['recency','frequency','monetary']]))
    candidates=[]
    for k in range(2,min(9,len(r))):
        labels=KMeans(n_clusters=k,n_init=10,random_state=42).fit_predict(x)
        if len(set(labels))!=k: continue
        stability=[adjusted_rand_score(labels,KMeans(n_clusters=k,n_init=10,random_state=s).fit_predict(x)) for s in (7,19,73)]
        counts=np.bincount(labels,minlength=k)
        candidates.append(dict(k=k,silhouette=float(silhouette_score(x,labels,sample_size=min(2000,len(r)),random_state=42)),davies_bouldin=float(davies_bouldin_score(x,labels)),mean_seed_ari=float(np.mean(stability)),min_cluster_fraction=float(counts.min()/len(r)),counts=counts.tolist()))
    eligible=[c for c in candidates if c['min_cluster_fraction']>=.05 and c['mean_seed_ari']>=.8]
    return dict(customers=len(r),cutoff=cutoff,transform='log1p then standard scaling',selection=max(eligible,key=lambda c:c['silhouette']) if eligible else None,candidates=candidates,selection_policy='minimum 5% cluster share and mean seed ARI >= 0.8; exploratory thresholds')

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('workbook',type=Path); p.add_argument('--cutoff',required=True); p.add_argument('--output',type=Path,required=True); a=p.parse_args()
    report=evaluate(adapt(pd.read_excel(a.workbook)),a.cutoff)
    with a.workbook.open('rb') as f: report['dataset_sha256']=hashlib.file_digest(f,'sha256').hexdigest()
    a.output.parent.mkdir(parents=True,exist_ok=True); a.output.write_text(json.dumps(report,indent=2))
