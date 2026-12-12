import json,hashlib
from pathlib import Path
import pytest
from api.routes import ulb
from monitoring.model_release import register

def test_calibration_registry_gate(tmp_path,monkeypatch):
    model=tmp_path/"model.joblib";model.write_bytes(b"test bytes only")
    digest=hashlib.sha256(model.read_bytes()).hexdigest()
    data="a"*64
    c=tmp_path/"calibration.json";d=tmp_path/"drift-reference.json";r=tmp_path/"release.json"
    c.write_text(json.dumps(dict(model_sha256=digest,dataset_sha256=data,raw={"brier":.2,"log_loss":.5},calibrated={"brier":.1,"log_loss":.4},coefficient=1.,intercept=-2.,threshold=.5,research_gate_passed=True)))
    d.write_text(json.dumps(dict(model_sha256=digest,dataset_sha256=data,reference_features={"amount":{}})))
    assert register(model,c,d,r)["state"]=="research_candidate"
    monkeypatch.setattr(ulb,"ARTIFACT",model)
    assert ulb.load_calibration()==(1.,-2.,.5)
    d.write_text(d.read_text()+" ")
    with pytest.raises(ValueError,match="Registry"):ulb.load_calibration()