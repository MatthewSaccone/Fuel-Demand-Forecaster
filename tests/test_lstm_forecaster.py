import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from integrate_lstm_notebook import integrate, PLACEHOLDER
from lstm_forecaster import FuelLSTM, LSTMConfig, fit_lstm, load_demo_data, make_sequences, predict_next, save_results

ROOT = Path(__file__).resolve().parents[1]


def synthetic():
    t = np.arange(60, dtype=float)
    return pd.DataFrame({'demand': 100 + t + 5*np.sin(t/3), 'price': 20 + np.cos(t/3)},
                        index=pd.date_range('2020-01-01', periods=len(t), freq='MS'))


@pytest.fixture
def config():
    return LSTMConfig(lookback=4, hidden_size=8, num_layers=1, epochs=3, patience=2, batch_size=8)


def test_sequences_exclude_current_target_row():
    x = np.arange(12).reshape(6, 2)
    y = np.arange(6) * 10
    windows, labels, positions = make_sequences(x, y, 3)
    assert windows.shape == (3, 3, 2)
    np.testing.assert_array_equal(windows[0], x[:3])
    np.testing.assert_array_equal(labels, [30, 40, 50])
    np.testing.assert_array_equal(positions, [3, 4, 5])


def test_model_output_shape(config):
    assert FuelLSTM(2, config)(torch.ones(5, 4, 2)).shape == (5,)


def test_real_data_loads():
    frame = load_demo_data(ROOT / 'dataset' / 'legacy')
    assert len(frame) == 408
    assert frame.index[0] == pd.Timestamp('1990-01-01')
    assert frame.index[-1] == pd.Timestamp('2023-12-01')
    assert not frame.isna().any().any()


def test_alignment_and_metrics(config):
    frame = synthetic()
    result = fit_lstm(frame, 'demand', ['price'], train_end=48, config=config)
    assert result.predictions.index.equals(frame.index[48:])
    np.testing.assert_allclose(result.predictions.actual, frame.demand.iloc[48:])
    np.testing.assert_allclose(result.predictions.persistence, frame.demand.iloc[47:-1])
    assert np.isfinite(result.metrics.to_numpy()).all()
    assert 1 <= result.metadata['best_epoch'] <= config.epochs


def test_test_values_do_not_affect_training_or_first_prediction(config):
    frame = synthetic()
    changed = frame.copy()
    changed.iloc[48:] += 10000
    original = fit_lstm(frame, 'demand', ['price'], train_end=48, config=config)
    altered = fit_lstm(changed, 'demand', ['price'], train_end=48, config=config)
    np.testing.assert_allclose(original.x_scaler.mean_, frame[['demand', 'price']].iloc[:48].mean())
    np.testing.assert_array_equal(original.x_scaler.mean_, altered.x_scaler.mean_)
    np.testing.assert_array_equal(original.y_scaler.mean_, altered.y_scaler.mean_)
    pd.testing.assert_frame_equal(original.history, altered.history)
    for key, weights in original.model.state_dict().items():
        torch.testing.assert_close(weights, altered.model.state_dict()[key], rtol=0, atol=0)
    assert original.predictions.lstm.iloc[0] == altered.predictions.lstm.iloc[0]


def test_invalid_input(config):
    frame = synthetic()
    with pytest.raises(ValueError, match='chronologically sorted'):
        fit_lstm(frame.iloc[::-1], 'demand', ['price'], config=config)
    frame.iloc[0, 0] = np.nan
    with pytest.raises(ValueError, match='missing or infinite'):
        fit_lstm(frame, 'demand', ['price'], config=config)


def test_save_outputs(tmp_path, config):
    result = fit_lstm(synthetic(), 'demand', ['price'], config=config)
    save_results(result, tmp_path)
    assert {p.name for p in tmp_path.iterdir()} == {'predictions.csv', 'metrics.csv', 'training_history.csv',
        'run_metadata.json', 'lstm_checkpoint.pt', 'predictions.png', 'training_history.png'}
    checkpoint = torch.load(tmp_path / 'lstm_checkpoint.pt', weights_only=True)
    assert checkpoint['metadata']['target'] == 'demand'


def test_notebook_integration_preserves_other_cells(tmp_path):
    cells = [{'cell_type': 'markdown', 'source': ['Other section']},
             {'cell_type': 'markdown', 'source': ['## 4.3 LSTM']},
             {'cell_type': 'code', 'source': [PLACEHOLDER], 'outputs': [], 'execution_count': None},
             {'cell_type': 'code', 'source': ['other_model()']}]
    path = tmp_path / 'final.ipynb'
    path.write_text(json.dumps({'cells': cells}), encoding='utf-8')
    integrate(path)
    updated = json.loads(path.read_text(encoding='utf-8'))['cells']
    assert updated[0] == cells[0] and updated[3] == cells[3]
    assert 'fit_lstm' in ''.join(updated[2]['source'])
    previous = path.read_bytes()
    integrate(path)
    assert path.read_bytes() == previous


def test_predict_next(config):
    frame = synthetic()
    result = fit_lstm(frame, 'demand', ['price'], config=config)
    assert np.isfinite(predict_next(result, frame))
    with pytest.raises(ValueError, match='enough chronologically'):
        predict_next(result, frame.iloc[:2])
