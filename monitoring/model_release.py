"""Hash-bound release registry, only for local trusted training outputs."""
import hashlib,json,math,os,tempfile,re
from pathlib import Path

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def verify(model,calibration,drift):
    c=json.loads(Path(calibration).read_text());d=json.loads(Path(drift).read_text());digest=sha(model)
    reasons=[]
    if c.get('model_sha256')!=digest or d.get('model_sha256')!=digest:reasons.append('artifact_mismatch')
    if not re.fullmatch(r'[a-f0-9]{64}',str(c.get('dataset_sha256'))) or c.get('dataset_sha256')!=d.get('dataset_sha256'):reasons.append('dataset_mismatch')
    try:
        raw=c['raw'];cal=c['calibrated'];v=[raw['brier'],cal['brier'],raw['log_loss'],cal['log_loss'],c['coefficient'],c['threshold']]
        if not all(type(x) in (float,int) and math.isfinite(x) for x in v) or not(c['coefficient']>0 and 0<c['threshold']<1 and 0<=cal['brier']<=raw['brier']<=1 and 0<=cal['log_loss']<=raw['log_loss']):reasons.append('calibration_failed')
    except (KeyError,TypeError):reasons.append('invalid_calibration')
    if c.get('research_gate_passed') is not True:reasons.append('gate_failed')
    if not d.get('reference_features'):reasons.append('reference_missing')
    return {'model_sha256':digest,'calibration_sha256':sha(calibration),'drift_reference_sha256':sha(drift),'state':'research_candidate' if not reasons else 'blocked','reasons':reasons,'production_approved':False,'automatic_payment_decisions':False}

def register(model,calibration,drift,output):
    result=verify(model,calibration,drift);output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(dir=output.parent)
    try:
        with os.fdopen(fd,'w') as f:json.dump(result,f,indent=2,allow_nan=False)
        os.replace(tmp,output)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)
    return result
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--model',default='artifacts/ulb/model.joblib');p.add_argument('--calibration',default='artifacts/ulb/calibration.json');p.add_argument('--drift',default='artifacts/ulb/drift-reference.json');p.add_argument('--out',default='artifacts/ulb/release.json');a=p.parse_args();r=register(a.model,a.calibration,a.drift,a.out);print(json.dumps(r,indent=2));raise SystemExit(r['state']=='blocked')
