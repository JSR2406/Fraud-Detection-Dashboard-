"""Separate ULB research scoring API; never replaces the IEEE-CIS model."""
from functools import lru_cache
from pathlib import Path
import math
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field, ConfigDict, field_validator
from api.security import require_api_key

router=APIRouter(prefix="/ulb",tags=["ULB research scoring"])
FEATURES=["time"]+[f"v{i}" for i in range(1,29)]+["amount"]
ARTIFACT=Path(__file__).resolve().parents[2]/"artifacts"/"ulb"/"model.joblib"

class Transaction(BaseModel):
    model_config=ConfigDict(extra="forbid")
    time:float=Field(ge=0)
    amount:float=Field(ge=0)
    components:list[float]=Field(min_length=28,max_length=28)
    @field_validator("components")
    @classmethod
    def finite_components(cls,values):
        if not all(math.isfinite(x) for x in values):
            raise ValueError("components must be finite")
        return values
    @field_validator("time","amount")
    @classmethod
    def finite_scalar(cls,value):
        if not math.isfinite(value):
            raise ValueError("value must be finite")
        return value

@lru_cache(maxsize=1)
def load_ulb():
    # Only the fixed locally generated artifact is loaded. Never load a user-uploaded pickle.
    import joblib
    if not ARTIFACT.is_file():
        return None
    bundle=joblib.load(ARTIFACT)
    if list(bundle["features"])!=FEATURES or not 0<=float(bundle["threshold"])<=1:
        raise ValueError("ULB artifact schema mismatch")
    return bundle

@router.post("/score",dependencies=[Depends(require_api_key)])
def score(body:Transaction):
    try:
        bundle=load_ulb()
    except Exception as exc:
        raise HTTPException(503,"ULB artifact unavailable or invalid") from exc
    if bundle is None:
        raise HTTPException(503,"ULB model unavailable")
    import pandas as pd
    frame=pd.DataFrame([[body.time,*body.components,body.amount]],columns=FEATURES)
    try:
        risk=float(bundle["model"].predict_proba(frame)[0,1])
        if not math.isfinite(risk) or not 0<=risk<=1:
            raise ValueError("invalid model output")
    except Exception as exc:
        raise HTTPException(503,"ULB scoring unavailable") from exc
    threshold=float(bundle["threshold"])
    return {"score":risk,"threshold":threshold,"flagged_for_review":risk>=threshold,
            "model":"ulb-lightgbm-chronological","score_calibrated":False,
            "scope":"Historical anonymized ULB PCA features; research only, not a payment decision"}

def load_calibration():
    import json, hashlib
    path=ARTIFACT.with_name("calibration.json")
    from monitoring.model_release import verify
    release=verify(ARTIFACT,path,ARTIFACT.with_name("drift-reference.json"))
    receipt=json.loads(ARTIFACT.with_name("release.json").read_text(encoding="utf-8"))
    if release["state"]!="research_candidate" or release!=receipt:
        raise ValueError("Registry integrity gate failed")
    policy=json.loads(path.read_text(encoding="utf-8"))
    if policy.get("research_gate_passed") is not True or policy["model_sha256"]!=hashlib.sha256(ARTIFACT.read_bytes()).hexdigest():
        raise ValueError("Calibration policy invalid or model mismatch")
    a,b,t=(float(policy[k]) for k in ("coefficient","intercept","threshold"))
    if not all(math.isfinite(x) for x in (a,b,t)) or a<=0 or not 0<t<1:
        raise ValueError("Invalid calibration parameters")
    return a,b,t

def apply_calibration(raw,a,b):
    p=max(1e-7,min(1-1e-7,raw))
    z=a*math.log(p/(1-p))+b
    return 1/(1+math.exp(-z)) if z>=0 else math.exp(z)/(1+math.exp(z))

@router.post("/score/calibrated",dependencies=[Depends(require_api_key)])
def score_calibrated(body:Transaction):
    try:
        a,b,threshold=load_calibration()
    except (OSError,ValueError,KeyError,TypeError) as exc:
        raise HTTPException(503,"Verified calibration policy unavailable") from exc
    raw=score(body)
    p=apply_calibration(raw["score"],a,b)
    return {"score":p,"raw_score":raw["score"],"threshold":threshold,"flagged_for_review":p>=threshold,"score_calibrated":True,"model":raw["model"],"scope":"Historical ULB research; not a payment decision"}
