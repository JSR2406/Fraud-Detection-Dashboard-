"""Evaluate fixed log-RFM model on a later customer snapshot."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import adjusted_rand_score
from fraud_ml.customer_intelligence import segment
from fraud_ml.retail_experiment import adapt

def validate(rows,early,late,k=2):
    if pd.Timestamp(early)>=pd.Timestamp(late): raise ValueError('cutoffs must increase')
    a=segment(rows,early,2); b=segment(rows,late,2)
    cols=['recency','frequency','monetary']
    scaler=StandardScaler().fit(np.log1p(a[cols]))
    model=KMeans(n_clusters=k,n_init=10,random_state=42).fit(scaler.transform(np.log1p(a[cols])))
    x=pd.Series(model.labels_,index=a.index)
    y=pd.Series(model.predict(scaler.transform(np.log1p(b[cols]))),index=b.index)
    common=x.index.intersection(y.index)
    if not len(common): raise ValueError('no shared customers')
    b['cluster']=y
    profiles=b.groupby('cluster').agg(customers=('recency','size'),median_recency=('recency','median'),median_frequency=('frequency','median'),median_monetary=('monetary','median')).reset_index()
    return dict(train_cutoff=early,evaluation_cutoff=late,train_customers=len(a),evaluation_customers=len(b),shared_customers=len(common),new_customers=len(b)-len(common),assignment_agreement=float((x.loc[common]==y.loc[common]).mean()),temporal_ari=float(adjusted_rand_score(x.loc[common],y.loc[common])),profiles=profiles.to_dict('records'))

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('workbook'); p.add_argument('--early',required=True); p.add_argument('--late',required=True); p.add_argument('--output',type=Path,required=True); a=p.parse_args()
    report=validate(adapt(pd.read_excel(a.workbook)),a.early,a.late)
    a.output.write_text(json.dumps(report,indent=2))
