"""Run segmentation against an operator-provided UCI Online Retail workbook."""
import argparse,json,hashlib
from pathlib import Path
import pandas as pd
from fraud_ml.segmentation_algorithms import compare_algorithms

def adapt(df):
    r=df.rename(columns={'CustomerID':'customer','InvoiceNo':'order','InvoiceDate':'date'})
    r=r.loc[~r['order'].astype(str).str.startswith('C') & (r['Quantity']>0) & (r['UnitPrice']>0)].copy()
    r['amount']=r['Quantity']*r['UnitPrice']
    return r[['customer','order','date','amount']]

def main():
    p=argparse.ArgumentParser(); p.add_argument('workbook',type=Path); p.add_argument('--cutoff',required=True); p.add_argument('--output',type=Path,required=True); p.add_argument('--mlflow',action='store_true'); a=p.parse_args()
    with a.workbook.open('rb') as f: digest=hashlib.file_digest(f,'sha256').hexdigest()
    results=compare_algorithms(adapt(pd.read_excel(a.workbook)),a.cutoff)
    report={'dataset_sha256':digest,'cutoff':a.cutoff,'algorithms':results}
    if a.mlflow:
        import mlflow
        with mlflow.start_run(run_name='customer-segmentation'):
            mlflow.log_params({'dataset_sha256':digest,'cutoff':a.cutoff})
            for name,metrics in results.items():
                mlflow.log_metrics({name+'_'+k:v for k,v in metrics.items() if v is not None})
    a.output.parent.mkdir(parents=True,exist_ok=True); a.output.write_text(json.dumps(report,indent=2),encoding='utf-8')
if __name__=='__main__': main()
