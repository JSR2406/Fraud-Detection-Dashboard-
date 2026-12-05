"""Evaluate RFM cluster candidates using internal validation metrics."""
from sklearn.metrics import silhouette_score,davies_bouldin_score,calinski_harabasz_score
from sklearn.preprocessing import StandardScaler
from fraud_ml.customer_intelligence import segment

def compare_clusters(rows,cutoff,candidates=(2,3,4,5)):
    results=[]
    for k in candidates:
        r=segment(rows,cutoff,k)
        x=StandardScaler().fit_transform(r[['recency','frequency','monetary']])
        labels=r.cluster
        if not 2<=labels.nunique()<len(r): continue
        results.append({'k':k,'customers':len(r),'silhouette':float(silhouette_score(x,labels,sample_size=min(2000,len(r)),random_state=42)),'davies_bouldin':float(davies_bouldin_score(x,labels)),'calinski_harabasz':float(calinski_harabasz_score(x,labels))})
    return sorted(results,key=lambda r:(-r['silhouette'],r['k']))
