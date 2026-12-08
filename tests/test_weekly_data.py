from io import BytesIO
import numpy as np
import pandas as pd
import pytest

from fuel_forecaster.data import SERIES, TARGET, FEATURES, build_dataset, parse_workbook, load_processed, read_raw
from fuel_forecaster.experiment import shared_split, train_weekly
from fuel_forecaster.models.lstm import LSTMConfig, fit_lstm, make_sequences, predict_aligned, save_results


def raw_fixture():
    dates = pd.date_range('2020-01-03', periods=240, freq='W-FRI')
    t = np.arange(len(dates), dtype=float)
    return {name: pd.Series(1000 + i*100 + t + 20*np.sin(t/7),
                            index=dates-pd.Timedelta(days=4 if weekday=='Monday' else 0), name=name)
            for i, (name, (_, _, weekday)) in enumerate(SERIES.items())}


def processed(raw=None):
    raw = raw if raw is not None else raw_fixture()
    idx = raw[TARGET].index
    return build_dataset(raw, str(idx[0].date()), str(idx[-1].date()))


def test_parse_workbook():
    dates = pd.date_range('2020-01-03', periods=3, freq='W-FRI')
    buf = BytesIO()
    with pd.ExcelWriter(buf, engine='openpyxl') as writer:
        pd.DataFrame({'Date': dates, 'Series title': [100., 200., 300.]}).to_excel(writer, sheet_name='Data 1', startrow=2, index=False)
    out = parse_workbook(buf.getvalue(), TARGET)
    assert out.tolist() == [100., 200., 300.]
    assert out.index.equals(dates)


def test_weekly_alignment_and_features():
    raw = raw_fixture(); df, meta = processed(raw)
    assert list(df.columns) == [TARGET, *FEATURES]
    assert len(df) == 188 and meta['warmup_weeks'] == 52
    np.testing.assert_allclose(df[TARGET], raw[TARGET].iloc[52:])
    np.testing.assert_allclose(df['gasoline_demand_lag_2'], raw[TARGET].iloc[50:-2])
    np.testing.assert_allclose(df['gasoline_price_lag_2'], raw['gasoline_price'].iloc[50:-2])
    np.testing.assert_allclose(df['gasoline_demand_lag_52'], raw[TARGET].iloc[:-52])
    assert df.index.to_series().diff().dropna().eq(pd.Timedelta(days=7)).all()


def test_future_changes_cannot_change_known_features():
    raw = raw_fixture(); original, _ = processed(raw)
    date = raw[TARGET].index[150]
    changed = {k: v.copy() for k,v in raw.items()}
    for k, s in changed.items():
        threshold = date - pd.Timedelta(days=4 if SERIES[k][2]=='Monday' else 0)
        s.loc[threshold:] += 500
    alternative, _ = processed(changed)
    pd.testing.assert_frame_equal(original.loc[:date+pd.Timedelta(weeks=1), FEATURES], alternative.loc[:date+pd.Timedelta(weeks=1), FEATURES])


def test_missing_target_and_predictor_gaps():
    raw = raw_fixture(); raw[TARGET].iloc[100] = np.nan
    with pytest.raises(ValueError, match='Missing demand'):
        processed(raw)
    raw = raw_fixture(); raw['gasoline_price'].iloc[100] = np.nan
    df, meta = processed(raw)
    assert meta['missing_raw_values']['gasoline_price'] == 1
    assert df.loc[raw[TARGET].index[102], 'gasoline_price_lag_2'] == raw['gasoline_price'].iloc[99]
    raw['gasoline_price'].iloc[100:104] = np.nan
    with pytest.raises(ValueError, match='unresolved predictor gaps'):
        processed(raw)


def test_raw_processed_roundtrip(tmp_path):
    raw = raw_fixture()
    for name, s in raw.items():
        s.rename_axis('date').to_csv(tmp_path / f'{name}.csv')
    df, _ = processed(read_raw(tmp_path))
    path = tmp_path / 'processed.csv'; df.to_csv(path)
    pd.testing.assert_frame_equal(df, load_processed(path), check_freq=False)


def test_shared_windows_and_embargo():
    df, _ = processed(); split = shared_split(df, 12)
    x, y, positions = make_sequences(df[FEATURES].to_numpy(), df[TARGET].to_numpy(), 12, aligned=True)
    np.testing.assert_allclose(split.X_test.iloc[0], x[positions == split.split][0].flatten(), rtol=1e-6)
    assert split.X_train.index[-1] == split.X_test.index[0] - pd.Timedelta(weeks=2)
    assert split.X_fit.index[-1] == split.X_val.index[0] - pd.Timedelta(weeks=2)
    assert split.y_test.index.equals(df.index[split.split:])


def test_weekly_model_and_baselines(tmp_path):
    df, _ = processed(); config = LSTMConfig(lookback=12, hidden_size=8, num_layers=1, epochs=3, patience=2)
    result = train_weekly(df, config)
    split = shared_split(df, 12)
    assert result.predictions.index.equals(split.y_test.index)
    assert result.metadata['label_embargo_weeks'] == 1
    assert result.metadata['train_rows'] == split.split-1
    np.testing.assert_allclose(result.predictions.persistence, df.loc[split.y_test.index, 'gasoline_demand_lag_2'])
    np.testing.assert_allclose(result.predictions.seasonal_naive, df.loc[split.y_test.index, 'gasoline_demand_lag_52'])
    assert np.isfinite(result.metrics.to_numpy()).all()
    assert np.isfinite(predict_aligned(result, df))
    save_results(result, tmp_path)
    assert (tmp_path/'predictions.png').exists()


def test_embargo_prevents_unreleased_label_leakage():
    df, _ = processed(); config = LSTMConfig(lookback=12, hidden_size=8, num_layers=1, epochs=2)
    split = shared_split(df, 12)
    original = train_weekly(df, config)
    changed = df.copy(); changed.iloc[split.split-1:, 0] += 100000
    changed.iloc[split.split+1:, 1:] += 100000
    alternative = train_weekly(changed, config)
    pd.testing.assert_frame_equal(original.history, alternative.history)
    assert original.predictions.lstm.iloc[0] == alternative.predictions.lstm.iloc[0]
    assert original.y_scaler.mean_[0] == alternative.y_scaler.mean_[0]
    with pytest.raises(ValueError, match='exclude the raw target'):
        fit_lstm(df, TARGET, [TARGET], config=config, aligned=True, embargo=1)
