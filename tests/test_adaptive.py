import numpy as np
import pandas as pd
from fuel_forecaster import adaptive as a


def test_embargo_and_blocks():
    assert list(a.blocks(100,115,7))==[(99,100,107),(106,107,114),(113,114,115)]
    assert list(a.blocks(100,115,0))==[(99,100,115)]


def test_guard_blends_toward_available_anchor():
    p=pd.DataFrame({'lstm':[100.,100.,100.],'persistence':[80.,80.,80.],'stress':[0.,1.,4.]})
    np.testing.assert_allclose(a.blend(p,.8,True),[96,96,84])
    np.testing.assert_allclose(a.blend(p,1.,False),p.lstm)


def test_rolling_refits_never_receive_unavailable_labels(monkeypatch):
    idx=pd.date_range('2000-01-07',periods=80,freq='W-FRI')
    frame=pd.DataFrame({a.TARGET:np.arange(80.),a.ANCHOR:100.,'gasoline_demand_mean_13':95.,'gasoline_demand_lag_52':90.},index=idx)
    fits=[]
    def train(hist,trial,fit_end,**kwargs):
        assert len(hist)==fit_end
        fits.append(fit_end)
        return None,None,None,1,[]
    def predict(hist,trial,model,xs,ys,start,device):
        assert fits[-1]==start-1
        return np.full(len(hist)-start,101.),np.arange(start,len(hist))
    monkeypatch.setattr(a,'train_model',train);monkeypatch.setattr(a,'predict_frame',predict)
    p=a.rolling_predict(frame,60,80,7,epochs=1)
    assert fits==[59,66,73]
    assert p.index.equals(idx[60:])
    assert 'actual' not in p
