from dataclasses import replace
import numpy as np
from fastapi.testclient import TestClient
from api import security
from api.main import create_app
from api.routes import ulb

PAYLOAD={"time":1.0,"amount":42.0,"components":[0.0]*28}
AUTH={"X-API-Key":"ulb-test-key"}

def test_ulb_contract(monkeypatch):
    monkeypatch.setattr(security,"settings",replace(security.settings,api_key="ulb-test-key"))
    class Model:
        def predict_proba(self,frame):
            assert list(frame.columns)==ulb.FEATURES
            assert frame.iloc[0]["amount"]==42
            return np.array([[.2,.8]])
    monkeypatch.setattr(ulb,"load_ulb",lambda:{"model":Model(),"threshold":.75,"features":ulb.FEATURES})
    c=TestClient(create_app())
    assert c.post("/api/v1/ulb/score",json=PAYLOAD).status_code==401
    assert c.post("/api/v1/ulb/score",headers=AUTH,json={**PAYLOAD,"components":[0]}).status_code==422
    assert c.post("/api/v1/ulb/score",headers=AUTH,json={**PAYLOAD,"amount":-1}).status_code==422
    r=c.post("/api/v1/ulb/score",headers=AUTH,json=PAYLOAD)
    assert r.status_code==200 and r.json()["flagged_for_review"] and not r.json()["score_calibrated"]
    monkeypatch.setattr(ulb,"load_ulb",lambda:None)
    assert c.post("/api/v1/ulb/score",headers=AUTH,json=PAYLOAD).status_code==503

def test_real_ulb_artifact(monkeypatch):
    import pytest
    if not ulb.ARTIFACT.is_file():
        pytest.skip("local research artifact not present")
    monkeypatch.setattr(security,"settings",replace(security.settings,api_key="ulb-test-key"))
    r=TestClient(create_app()).post("/api/v1/ulb/score",headers=AUTH,json=PAYLOAD)
    assert r.status_code==200,r.text
    assert 0<=r.json()["score"]<=1
