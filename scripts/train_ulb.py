"""Chronological ULB credit-card fraud baseline (separate from IEEE-CIS pipeline)."""
import json,hashlib
from pathlib import Path
import numpy as np,pandas as pd,joblib
from lightgbm import LGBMClassifier
from sklearn.metrics import average_precision_score,roc_auc_score,precision_recall_curve,precision_score,recall_score,f1_score,confusion_matrix
def main():
    path=Path("data/creditcard.arff")
    columns=[]
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.lower().startswith("@attribute"):
                columns.append(line.split()[1].strip("'").strip('"'))
            if line.strip().lower()=="@data":break
        df=pd.read_csv(f,names=columns)
    df.columns=[c.lower() for c in df.columns]
    df["class"]=df["class"].astype(str).str.strip("'").astype(int)
    df=df.sort_values("time",kind="stable").reset_index(drop=True)
    # Chronological boundaries with no identical timestamp crossing.
    a=df.time.iloc[int(.6*len(df))];b=df.time.iloc[int(.8*len(df))]
    splits=[df[df.time<a],df[(df.time>=a)&(df.time<b)],df[df.time>=b]]
    X=[s.drop(columns="class") for s in splits]; y=[s["class"] for s in splits]
    model=LGBMClassifier(n_estimators=150,learning_rate=.05,num_leaves=15,n_jobs=2,random_state=42,class_weight="balanced",verbosity=-1)
    model.fit(X[0],y[0])
    v=model.predict_proba(X[1])[:,1]; p,r,t=precision_recall_curve(y[1],v)
    scores=2*p[:-1]*r[:-1]/np.maximum(p[:-1]+r[:-1],1e-12)
    threshold=float(t[int(np.argmax(scores))])
    test=model.predict_proba(X[2])[:,1]; pred=test>=threshold
    report={"dataset":"OpenML 1597 ULB creditcard","split_counts":[len(s) for s in splits],"positives":[int(k.sum()) for k in y],"threshold":threshold,"threshold_selection":"validation max F1","test":{"roc_auc":roc_auc_score(y[2],test),"average_precision":average_precision_score(y[2],test),"precision":precision_score(y[2],pred,zero_division=0),"recall":recall_score(y[2],pred,zero_division=0),"f1":f1_score(y[2],pred,zero_division=0),"confusion_matrix":confusion_matrix(y[2],pred).tolist()},"scope":"historical anonymized ULB transactions; uncalibrated scores; separate model, not production API artifact"}
    out=Path("artifacts/ulb");out.mkdir(parents=True,exist_ok=True)
    joblib.dump({"model":model,"threshold":threshold,"features":list(X[0].columns)},out/"model.joblib")
    (out/"metrics.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
if __name__=="__main__":main()
