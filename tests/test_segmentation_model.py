import pandas as pd
import joblib
from fraud_ml.segmentation_model import fit_model, FEATURES

def test_persisted_pipeline(tmp_path):
    rows=pd.DataFrame([dict(customer=i,order=str(i),date='2011-11-01',amount=10.0+i*100) for i in range(12)])
    model,profiles=fit_model(rows,'2011-12-10')
    path=tmp_path/'model.joblib'
    joblib.dump(model,path)
    x=pd.DataFrame([[30,1,500]],columns=FEATURES)
    assert model.predict(x).tolist()==joblib.load(path).predict(x).tolist()
    assert sum(p['customers'] for p in profiles)==12
