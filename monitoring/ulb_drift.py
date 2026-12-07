"""Population Stability Index for historical ULB chronological monitoring."""
import numpy as np

def psi(reference,current,bins=10):
    if not 2<=bins<=50:raise ValueError("invalid bins")
    a=np.asarray(reference,dtype=float).reshape(-1)
    b=np.asarray(current,dtype=float).reshape(-1)
    x=a[np.isfinite(a)];y=b[np.isfinite(b)]
    missing_reference=1-len(x)/max(len(a),1)
    missing_current=1-len(y)/max(len(b),1)
    result={"reference_count":len(a),"current_count":len(b),"reference_missing_fraction":missing_reference,"current_missing_fraction":missing_current}
    if len(x)<2 or len(y)<2:
        return {**result,"psi":None,"status":"insufficient_data"}
    edges=np.unique(np.quantile(x,np.linspace(0,1,bins+1)[1:-1]))
    edges=np.r_[-np.inf,edges,np.inf]
    p=np.histogram(x,bins=edges)[0].astype(float)+.5
    q=np.histogram(y,bins=edges)[0].astype(float)+.5
    p/=p.sum();q/=q.sum()
    value=max(0.,float(np.sum((q-p)*np.log(q/p))))
    return {**result,"psi":value,"status":"review" if value>=.25 or abs(missing_current-missing_reference)>=.05 else "watch" if value>=.1 else "stable","bin_count":len(p)}
