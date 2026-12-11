import copy
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import nbformat
from fuel_forecaster import final_lstm as f
from scripts import finalize_lstm_notebook as installer


def test_frozen_config_matches_implementation():
    c = f.load_config()
    assert c['period'] == 52 and c['epochs'] == 26
    assert c['trial']['layers'] == 1 and c['trial']['lookback'] == 26
    assert c['holdout_rows'] == 48


def sample():
    idx = pd.date_range('2000-01-07', periods=180, freq='W-FRI', name='date')
    frame = pd.DataFrame({col: np.arange(len(idx), dtype=float)+100+i for i,col in enumerate([f.TARGET,*f.FEATURES])},index=idx)
    c = f.load_config()
    c.update(base_start=str(idx[0].date()),base_end=str(idx[-1].date()),base_rows=len(idx),base_hash_rounded8=f.fingerprint(frame.round(8)),pretest_hash_rounded8=f.fingerprint(frame.iloc[:int(len(frame)*.8)-f.EMBARGO].round(8)))
    return frame,c


def test_frozen_data_rejects_changed_test_values():
    frame,c=sample()
    assert f.verify_base(frame,c)==144
    frame.iloc[-1,0]+=1
    with pytest.raises(ValueError,match='Dataset differs'):
        f.verify_base(frame,c)


def test_historical_protocols_share_dates(monkeypatch):
    frame,c=sample(); calls=[]
    def predict(frame,start,end,period,device,threads,epochs):
        calls.append((start,end,period,epochs))
        rows=frame.iloc[start:end]
        return pd.DataFrame({'lstm':rows[f.TARGET]+period/52, 'persistence':rows[f.TARGET]+1,
                             'seasonal_naive':rows[f.TARGET]+2,'fit_last':str(frame.index[start-2].date())},index=rows.index)
    monkeypatch.setattr(f.adaptive,'rolling_predict',predict)
    pred=f.historical_predictions(frame,c)
    assert calls==[(144,180,0,26),(144,180,52,26)]
    assert pred.index.equals(f.shared_split(frame).y_test.index)
    assert f.score(pred).loc[f.FIXED,'RMSE']==0
    assert f.score(pred).loc[f.ADAPTIVE,'RMSE']==1


def test_notebook_update_preserves_other_cells(tmp_path):
    # The repo may already have the finalized notebook; use the known backup if present.
    root=Path(__file__).resolve().parents[1]
    nb=nbformat.read(root/'final.ipynb',4)
    i=next(i for i,c in enumerate(nb.cells) if c.source.startswith('## 4.3 LSTM'))
    path=tmp_path/'final.ipynb'; nbformat.write(nb,path)
    before=copy.deepcopy(nb)
    installer.update_notebook(path)
    after=nbformat.read(path,4)
    assert after.cells[:i]==before.cells[:i] and after.cells[i+2:]==before.cells[i+2:]
    assert after.cells[i+1].source==installer.CODE
    assert not installer.update_notebook(path)
    after.cells[i+1].source+='\n# Local edit'
    nbformat.write(after,path)
    with pytest.raises(ValueError,match='differ'):
        installer.update_notebook(path)
    assert nbformat.read(path,4).cells[i+1].source.endswith('# Local edit')
