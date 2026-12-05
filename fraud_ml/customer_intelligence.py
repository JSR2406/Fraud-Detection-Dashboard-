import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

def segment(rows, cutoff, k=3):
    df=rows.copy()
    df["date"]=pd.to_datetime(df["date"],utc=True)
    cutoff=pd.to_datetime(cutoff,utc=True)
    df=df[(df.date<cutoff)&(df.amount>0)].dropna(subset=["customer","order"])
    df=df.drop_duplicates()
    r=df.groupby("customer").agg(last=("date","max"),frequency=("order","nunique"),monetary=("amount","sum"))
    r["recency"]=(cutoff-r.pop("last")).dt.total_seconds()/86400
    if not 2<=k<=len(r): raise ValueError("invalid cluster count")
    x=StandardScaler().fit_transform(r[["recency","frequency","monetary"]])
    r["cluster"]=KMeans(n_clusters=k,n_init=10,random_state=42).fit_predict(x)
    r[["pc1","pc2"]]=PCA(n_components=2).fit_transform(x)
    return r
