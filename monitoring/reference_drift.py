"""Train-reference numeric distribution monitor, including missingness."""
import numpy as np

def _vector(values):
    x=np.asarray(values,dtype=float)
    if x.ndim!=1 or len(x)==0 or np.isinf(x).any(): raise ValueError('Expected nonempty numeric vector without infinities')
    return x

def fit_reference(values, bins=10):
    x=_vector(values); clean=x[~np.isnan(x)]
    if not isinstance(bins,int) or bins<2 or len(clean)<2: raise ValueError('Insufficient reference data')
    cuts=np.unique(np.quantile(clean,np.linspace(0,1,bins+1)[1:-1]))
    if np.min(clean)==np.max(clean):
        cuts=np.array([np.min(clean),np.nextafter(np.min(clean),np.inf)])
        if not np.isfinite(cuts[-1]): cuts=cuts[:1]
    return {'cuts':cuts.tolist(),'counts':_counts(x,cuts).tolist()}

def _counts(x,cuts):
    clean=x[~np.isnan(x)]
    return np.append(np.bincount(np.searchsorted(cuts,clean,side='right'),minlength=len(cuts)+1),np.isnan(x).sum())

def assess(reference, values, *, threshold=.2, min_count=100):
    x=_vector(values); cuts=np.asarray(reference['cuts'],dtype=float); old=np.asarray(reference['counts'],dtype=float)
    if len(old)!=len(cuts)+2 or not np.isfinite(old).all() or np.any(old<0) or old.sum()==0 or not np.isfinite(cuts).all() or np.any(np.diff(cuts)<=0) or threshold<=0 or min_count<1: raise ValueError('Invalid drift reference or configuration')
    new=_counts(x,cuts)
    p=(old+.5)/(old.sum()+.5*len(old)); q=(new+.5)/(new.sum()+.5*len(new))
    psi=float(np.sum((q-p)*np.log(q/p)))
    enough=min(len(x),old.sum())>=min_count
    return {'psi':psi,'status':('alert' if psi>=threshold else 'stable') if enough else 'insufficient_data','reference_count':int(old.sum()),'current_count':len(x),'reference_missing_rate':float(old[-1]/old.sum()),'current_missing_rate':float(new[-1]/len(x)),'threshold':threshold}
