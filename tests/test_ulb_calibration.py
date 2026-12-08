import numpy as np
from scripts.calibrate_ulb import fit_calibrator,logits,metrics
import pytest

def test_logit_and_fit():
    p=np.array([.01,.05,.2,.7,.9,.99])
    c=fit_calibrator(p,[0,0,0,1,1,1])
    q=c.predict_proba(logits(p))[:,1]
    assert np.all(np.diff(q)>0)
    assert np.isfinite(logits([0,1])).all()
    assert metrics([0,0,0,1,1,1],q,.5)["f1"]==1
    with pytest.raises(ValueError):fit_calibrator([.1,.2],[0,0])

def test_calibrated_api(monkeypatch):
    from dataclasses import replace
    from fastapi.testclient import TestClient
    from api import security
    from api.main import create_app
    from api.routes import ulb
    monkeypatch.setattr(security,"settings",replace(security.settings,api_key="calibration-test-key"))
    monkeypatch.setattr(ulb,"score",lambda body:{"score":.8,"model":"fixture"})
    monkeypatch.setattr(ulb,"load_calibration",lambda:(1.,-2.,.5))
    c=TestClient(create_app())
    p={"time":1,"amount":42,"components":[0]*28}
    assert c.post("/api/v1/ulb/score/calibrated",json=p).status_code==401
    r=c.post("/api/v1/ulb/score/calibrated",json=p,headers={"X-API-Key":"calibration-test-key"})
    assert r.status_code==200 and r.json()["score_calibrated"] and r.json()["score"]<.5
    def bad():raise ValueError("hash mismatch")
    monkeypatch.setattr(ulb,"load_calibration",bad)
    assert c.post("/api/v1/ulb/score/calibrated",json=p,headers={"X-API-Key":"calibration-test-key"}).status_code==503

def test_real_policy():
    from api.routes import ulb
    if not ulb.ARTIFACT.with_name("calibration.json").is_file():pytest.skip("Local artifact absent")
    a,b,t=ulb.load_calibration()
    assert 0<ulb.apply_calibration(.8,a,b)<1 and 0<t<1
