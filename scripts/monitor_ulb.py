"""Descriptive feature-shift audit on the same chronological ULB split."""
import json,hashlib,sys
from pathlib import Path
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from monitoring.ulb_drift import psi
from monitoring.reference_drift import fit_reference, assess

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
    df=df.sort_values("time",kind="stable").reset_index(drop=True)
    a=df.time.iloc[int(.6*len(df))];b=df.time.iloc[int(.8*len(df))]
    train=df[df.time<a];test=df[df.time>=b]
    features=[f"v{i}" for i in range(1,29)]+["amount"]
    report={"scope":"Historical distribution shift only, not concept drift or automatic retraining. Time excluded because chronological shift is expected.","dataset_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"reference_rows":len(train),"current_rows":len(test),"features":{c:psi(train[c],test[c]) for c in features}}
    references={c:fit_reference(train[c].to_numpy()) for c in features}
    report["frozen_reference_assessment"]={c:assess(references[c],test[c].to_numpy()) for c in features}
    artifact=Path("artifacts/ulb/model.joblib")
    Path("artifacts/ulb/drift-reference.json").write_text(json.dumps({"dataset_sha256":report["dataset_sha256"],"model_sha256":hashlib.sha256(artifact.read_bytes()).hexdigest(),"reference_rows":len(train),"reference_features":references},indent=2),encoding="utf-8")
    report["review_features"]=[c for c,r in report["features"].items() if r["status"]=="review"]
    report["watch_features"]=[c for c,r in report["features"].items() if r["status"]=="watch"]
    Path("artifacts/ulb/drift-report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps({k:report[k] for k in ("reference_rows","current_rows","review_features","watch_features")},indent=2))

if __name__=="__main__":main()
