"""Fit sigmoid calibration on validation ONLY; compare on previously inspected test split."""
import hashlib,json
from pathlib import Path
import joblib,numpy as np,pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss,log_loss,roc_auc_score,average_precision_score,precision_recall_curve,f1_score,precision_score,recall_score

def logits(p):
    p=np.clip(np.asarray(p,dtype=float),1e-7,1-1e-7)
    return np.log(p/(1-p)).reshape(-1,1)

def fit_calibrator(p,y):
    if len(np.unique(y))!=2:raise ValueError("Both classes required")
    return LogisticRegression(random_state=42,C=1.0,max_iter=1000).fit(logits(p),y)

def metrics(y,p,t):
    return {"brier":brier_score_loss(y,p),"log_loss":log_loss(y,p,labels=[0,1]),"roc_auc":roc_auc_score(y,p),"average_precision":average_precision_score(y,p),"f1":f1_score(y,p>=t,zero_division=0),"precision":precision_score(y,p>=t,zero_division=0),"recall":recall_score(y,p>=t,zero_division=0)}

def main():
    source=Path("data/creditcard.arff");root=Path("artifacts/ulb")
    base=root/"model.joblib";bundle=joblib.load(base)
    columns=[]
    with source.open(encoding="utf-8") as f:
        for line in f:
            if line.lower().startswith("@attribute"):columns.append(line.split()[1].strip("'").strip('"'))
            if line.strip().lower()=="@data":break
        df=pd.read_csv(f,names=columns)
    df.columns=[x.lower() for x in df.columns]
    df["class"]=df["class"].astype(str).str.strip("'").astype(int)
    df=df.sort_values("time",kind="stable").reset_index(drop=True)
    a=df.time.iloc[int(.6*len(df))];b=df.time.iloc[int(.8*len(df))]
    val=df[(df.time>=a)&(df.time<b)];test=df[df.time>=b]
    v=bundle["model"].predict_proba(val[bundle["features"]])[:,1]
    t=bundle["model"].predict_proba(test[bundle["features"]])[:,1]
    c=fit_calibrator(v,val["class"])
    cv=c.predict_proba(logits(v))[:,1];ct=c.predict_proba(logits(t))[:,1]
    p,r,thresholds=precision_recall_curve(val["class"],cv)
    threshold=float(thresholds[np.argmax(2*p[:-1]*r[:-1]/np.maximum(p[:-1]+r[:-1],1e-12))])
    report={"scope":"Historical ULB research; existing previously inspected chronological test cohort, no new blind test","validation_rows":len(val),"test_rows":len(test),"validation_positives":int(val["class"].sum()),"test_positives":int(test["class"].sum()),"model_sha256":hashlib.sha256(base.read_bytes()).hexdigest(),"dataset_sha256":hashlib.sha256(source.read_bytes()).hexdigest(),"coefficient":float(c.coef_[0,0]),"intercept":float(c.intercept_[0]),"threshold":threshold,"raw":metrics(test["class"],t,bundle["threshold"]),"calibrated":metrics(test["class"],ct,threshold)}
    report["research_gate_passed"]=bool(report["coefficient"]>0 and report["calibrated"]["brier"]<=report["raw"]["brier"] and report["calibrated"]["log_loss"]<=report["raw"]["log_loss"])
    out=root/"calibration.json";temp=out.with_suffix(".tmp");temp.write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8");temp.replace(out)
    print(json.dumps(report,indent=2),flush=True)
if __name__=="__main__":main()
