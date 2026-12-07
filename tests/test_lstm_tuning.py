import numpy as np
import pandas as pd
import pytest

from fuel_forecaster.data import TARGET, SERIES, build_dataset
from fuel_forecaster.tuning import (Trial, ANCHOR, candidates, validation_folds, prepare,
                                      train_model, predict_frame, search, evaluate)


def fixture():
    dates = pd.date_range('2000-01-07', periods=300, freq='W-FRI')
    t = np.arange(len(dates), dtype=float)
    raw = {name: pd.Series(5000 + i*100 + t + 50*np.sin(t/8) + 10*np.cos(t/2),
                    index=dates-pd.Timedelta(days=4 if weekday=='Monday' else 0), name=name)
           for i,(name,(_,_,weekday)) in enumerate(SERIES.items())}
    return build_dataset(raw, str(dates[0].date()), str(dates[-1].date()))[0]


def test_candidates_reproducible():
    assert candidates(20) == candidates(20)
    assert len(set(candidates(20))) == 20
    assert {x.mode for x in candidates(12)} == {'direct','residual'}
    assert {x.loss for x in candidates(12)} == {'mse','huber','mae'}


def test_fold_dates_and_embargo():
    folds = validation_folds(1414, 2)
    assert folds == [(849,850,1132),(1131,1132,1414)]
    for fit, start, end in folds:
        assert fit == start-1 and end-start == 282


def test_residual_scaler_and_causal_inference():
    frame = fixture(); trial = Trial(4,8,1,mode='residual')
    x,y,pos,xs,ys,anchor = prepare(frame,trial,100)
    assert ys.mean_[0] == pytest.approx((frame[TARGET]-frame[ANCHOR]).iloc[:100].mean())
    np.testing.assert_allclose(anchor,frame[ANCHOR])
    modified = frame.copy(); modified.iloc[100:,0] += 1e6
    _,_,_,xs2,ys2,_ = prepare(modified,trial,100)
    np.testing.assert_allclose(xs.mean_,xs2.mean_); np.testing.assert_allclose(ys.mean_,ys2.mean_)
    model,xs,ys,_,_ = train_model(frame.iloc[:100],trial,100,epochs=2,patience=1,seed=42,device='cpu')
    p,pos = predict_frame(frame,trial,model,xs,ys,100,'cpu')
    p2,pos2 = predict_frame(modified.drop(columns=TARGET),trial,model,xs,ys,100,'cpu')
    np.testing.assert_array_equal(p,p2); np.testing.assert_array_equal(pos,pos2)


def test_search_and_explicit_evaluation(tmp_path):
    frame = fixture(); split = int(len(frame)*.8); pre = frame.iloc[:split-1]
    trials = [Trial(4,8,1,mode='direct'),Trial(4,8,1,mode='residual',loss='huber')]
    tuning = tmp_path/'tuning'
    record = search(pre,trials,output=tuning,folds=2,epochs=2,patience=1,seeds=(42,43))
    assert (tuning/'best_config.json').exists()
    assert not (tuning/'predictions.csv').exists()
    table=pd.read_csv(tuning/'trials.csv')
    assert record['selected_trial'] == table.trial.iloc[0]
    assert len(pd.read_csv(tuning/'fold_metrics.csv')) == 8
    out=tmp_path/'evaluation'
    pred,metrics=evaluate(frame,record,output=out)
    assert pred.index.equals(frame.index[split:])
    np.testing.assert_allclose(pred.persistence,frame[ANCHOR].iloc[split:])
    assert np.isfinite(metrics.to_numpy()).all()
    assert (out/'lstm_seed_42.pt').exists() and (out/'lstm_seed_43.pt').exists()
    assert (out/'yearly_metrics.csv').exists()
    changed=frame.copy(); changed.iloc[0,0]+=1
    with pytest.raises(ValueError,match='does not match'):
        evaluate(changed,record,output=out)
