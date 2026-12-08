"""Chronological validation of periodic LSTM refitting and forecast blending."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from .data import ROOT,TARGET,FEATURES,load_processed,read_raw,build_dataset
from .tuning import Trial,train_model,predict_frame,fingerprint,validation_folds,ANCHOR
from .models.lstm import regression_metrics
from .experiment import EMBARGO

TRIAL=Trial(26,32,1,.15,.001,32,'direct','mse',.0001)
EPOCHS=26

def blocks(start,end,period):
    if start<2 or end<=start or period<0: raise ValueError('Invalid range')
    step=period or end-start
    for s in range(start,end,step): yield s-EMBARGO,s,min(s+step,end)

def rolling_predict(frame,start,end,period,device='cpu',threads=1,epochs=EPOCHS):
    parts=[]
    for fit,s,e in blocks(start,end,period):
        hist=frame.iloc[:fit]
        model,xs,ys,_,_=train_model(hist,TRIAL,fit,epochs=epochs,patience=1,seed=42,device=device,threads=threads)
        pred,pos=predict_frame(frame.iloc[:e],TRIAL,model,xs,ys,s,device)
        if not np.array_equal(pos,np.arange(s,e)): raise RuntimeError('Wrong forecast dates')
        threshold=max(float((hist[ANCHOR]-hist['gasoline_demand_mean_13']).abs().quantile(.99)),1.)
        t=frame.iloc[s:e]
        stress=(t[ANCHOR]-t['gasoline_demand_mean_13']).abs()/threshold
        parts.append(pd.DataFrame({'lstm':pred,'persistence':t[ANCHOR],'seasonal_naive':t['gasoline_demand_lag_52'],'stress':stress,'fit_last':str(hist.index[-1].date())},index=t.index))
    return pd.concat(parts)

def blend(p,weight,guard):
    if not 0<weight<=1: raise ValueError('Invalid weight')
    w=weight/np.maximum(1.,p.stress) if guard else weight
    return p.persistence+w*(p.lstm-p.persistence)

def search(frame,out,device='cpu',threads=1,periods=(0,104,52),epochs=EPOCHS):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);(out/'best_config.json').unlink(missing_ok=True)
    pre=frame.iloc[:int(len(frame)*.8)-EMBARGO].copy(); folds=validation_folds(len(pre),2,26)
    rows=[];best=None
    for period in periods:
        p=pd.concat([rolling_predict(pre.iloc[:e],s,e,period,device,threads,epochs) for _,s,e in folds]);actual=pre.loc[p.index,TARGET]
        for w in (.25,.5,.75,1.):
            for guard in (False,True):
                y=blend(p,w,guard);row={'period':period,'weight':w,'guard':guard,**regression_metrics(actual,y)};rows.append(row)
                if best is None or row['RMSE']<best['RMSE']: best=row;best_p=p.assign(actual=actual,forecast=y)
        pd.DataFrame(rows).sort_values('RMSE').to_csv(out/'trials.csv',index=False)
        print(f'period={period}: best validation RMSE={min(r["RMSE"] for r in rows if r["period"]==period):.2f}',flush=True)
    best_p.to_csv(out/'validation_predictions.csv')
    record={'version':1,'pretest_hash':fingerprint(pre),'base_rows':len(frame),'base_end':str(frame.index[-1].date()),'features':FEATURES,'epochs':epochs,'best':best,'validation_persistence':regression_metrics(best_p.actual,best_p.persistence),'limitation':'Exploratory design after inspection of 2019–2025; validation folds reused.'}
    (out/'best_config.json').write_text(json.dumps(record,indent=2),encoding='utf-8');print(json.dumps(record,indent=2),flush=True);return record

def evaluate(frame,record,out,device='cpu',threads=1,holdout=False,raw_dir=None,end='2026-11-27'):
    split=int(len(frame)*.8)
    if record['version']!=1 or record['features']!=FEATURES or record['base_rows']!=len(frame) or record['base_end']!=str(frame.index[-1].date()) or fingerprint(frame.iloc[:split-EMBARGO])!=record['pretest_hash']: raise ValueError('Configuration does not match base data')
    if holdout:
        extended,_=build_dataset(read_raw(raw_dir),end=end)
        if not extended.index[:len(frame)].equals(frame.index) or not np.allclose(extended.iloc[:len(frame)],frame,rtol=1e-10,atol=1e-9): raise ValueError('Raw data do not reproduce original prefix')
        start=len(frame);frame=extended
    else: start=split
    b=record['best'];p=rolling_predict(frame,start,len(frame),b['period'],device,threads,record['epochs']);p['forecast']=blend(p,b['weight'],b['guard']);p['actual']=frame.loc[p.index,TARGET]
    metrics=pd.DataFrame({name:regression_metrics(p.actual,p[col]) for name,col in [('Selected LSTM','forecast'),('Unblended LSTM','lstm'),('Persistence','persistence'),('Seasonal naive','seasonal_naive')]}).T
    out=Path(out);out.mkdir(parents=True,exist_ok=True);p.to_csv(out/'predictions.csv');metrics.to_csv(out/'metrics.csv',index_label='model')
    yearly=[{'year':year,'model':col,'weeks':len(g),**regression_metrics(g.actual,g[col])} for year,g in p.groupby(p.index.year) for col in ('forecast','lstm','persistence','seasonal_naive')];pd.DataFrame(yearly).to_csv(out/'yearly_metrics.csv',index=False)
    (out/'run_metadata.json').write_text(json.dumps({**record,'evaluation':'2026 holdout' if holdout else '2019–2025 exploratory','first':str(p.index[0]),'last':str(p.index[-1]),'rows':len(p)},indent=2),encoding='utf-8');print(metrics.to_string(),flush=True);return metrics

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['search','evaluate','holdout']);p.add_argument('--csv',type=Path);p.add_argument('--config',type=Path,default=ROOT/'outputs'/'adaptive_search'/'best_config.json');p.add_argument('--output-dir',type=Path);p.add_argument('--raw-dir',type=Path,default=ROOT/'dataset'/'raw');p.add_argument('--end',default='2026-11-27');p.add_argument('--device',choices=['cpu','cuda'],default='cpu');p.add_argument('--threads',type=int,default=1);p.add_argument('--periods',type=int,nargs='+',default=[0,104,52]);a=p.parse_args()
    frame=load_processed(a.csv);out=a.output_dir or ROOT/'outputs'/{'search':'adaptive_search','evaluate':'adaptive','holdout':'adaptive_holdout'}[a.command]
    if a.command=='search': search(frame,out,a.device,a.threads,a.periods)
    else: evaluate(frame,json.loads(a.config.read_text(encoding='utf-8')),out,a.device,a.threads,a.command=='holdout',a.raw_dir,a.end)

if __name__=='__main__': main()
