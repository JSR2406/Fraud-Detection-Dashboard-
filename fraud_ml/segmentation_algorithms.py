"""Compare unsupervised algorithms on the same cutoff-safe RFM features."""
import numpy as np
from sklearn.cluster import KMeans, DBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, adjusted_rand_score
from fraud_ml.customer_intelligence import segment

def compare_algorithms(rows,cutoff,k=3,eps=0.8,min_samples=3):
    r=segment(rows,cutoff,k)
    x=StandardScaler().fit_transform(r[['recency','frequency','monetary']])
    models={'kmeans':lambda seed:KMeans(n_clusters=k,n_init=10,random_state=seed),'gmm':lambda seed:GaussianMixture(n_components=k,random_state=seed,reg_covar=1e-5),'dbscan':lambda seed:DBSCAN(eps=eps,min_samples=min_samples)}
    results={}
    for name,factory in models.items():
        labels=factory(42).fit_predict(x); mask=labels!=-1
        count=len(np.unique(labels[mask])); n=int(mask.sum())
        score=float(silhouette_score(x[mask],labels[mask],sample_size=min(2000,n),random_state=42)) if 2<=count<n else None
        stability=None
        if name!='dbscan':
            stability=float(np.mean([adjusted_rand_score(labels,factory(seed).fit_predict(x)) for seed in (7,19,83)]))
        results[name]={'clusters':count,'noise_fraction':float(1-mask.mean()),'silhouette':score,'seed_stability_ari':stability}
    return results
