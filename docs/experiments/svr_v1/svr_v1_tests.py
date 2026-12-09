import numpy as np
import pandas as pd
import pytest

from fuel_forecaster.data import SERIES, TARGET, build_dataset
from fuel_forecaster.experiment import shared_split
from fuel_forecaster.models.svr import (ANCHOR_COLUMN, FINAL_CONFIG, SVRConfig, columns_for, default_grid,
                                        fit_predict_final, flatten_all, fold_masks, make_svr, refit_annually,
                                        search)


def frame(periods=320):
    dates = pd.date_range('2015-01-02', periods=periods, freq='W-FRI')
    t = np.arange(len(dates), dtype=float)
    raw = {name: pd.Series(5000 + i * 100 + 3 * t + 200 * np.sin(2 * np.pi * t / 52),
                           index=dates - pd.Timedelta(days=4 if weekday == 'Monday' else 0), name=name)
           for i, (name, (_, _, weekday)) in enumerate(SERIES.items())}
    df, _ = build_dataset(raw, str(dates[0].date()), str(dates[-1].date()))
    return df


def test_feature_sets_are_subsets_of_shared_columns():
    p = shared_split(frame(), 26)
    cols = list(p.X_train.columns)
    assert len(cols) == 312
    assert len(columns_for('current', cols)) == 12
    assert len(columns_for('current+demand8', cols)) == 19
    assert len(columns_for('current+demand8+prices4', cols)) == 28
    assert columns_for('all', cols) == cols
    with pytest.raises(ValueError):
        columns_for('nope', cols)


def test_predictions_align_with_shared_test_dates():
    p = shared_split(frame(), 26)
    pred = fit_predict_final(p.X_train, p.y_train, p.X_test)
    assert pred.index.equals(p.y_test.index) and np.isfinite(pred).all()


def test_residual_target_extrapolates_beyond_training_range():
    """An RBF SVR on levels is capped near the training maximum; residual is not."""
    p = shared_split(frame(), 26)
    shifted = p.X_test.copy()
    shifted[[c for c in shifted if c.startswith('gasoline_demand')]] += 3000
    level = make_svr(SVRConfig('current', 'level', 'rbf', 10, 1.0, 0.1)).fit(p.X_train, p.y_train)
    resid = make_svr(SVRConfig('current', 'residual', 'rbf', 10, 1.0, 0.1)).fit(p.X_train, p.y_train)
    assert level.predict(shifted).max() < p.y_train.max() + 500
    assert resid.predict(shifted).min() > p.y_train.max()


def test_scalers_fit_on_training_rows_only():
    p = shared_split(frame(), 26)
    model = make_svr(FINAL_CONFIG).fit(p.X_train, p.y_train)
    scaler = model.model_.regressor_.named_steps['scale']
    np.testing.assert_allclose(scaler.mean_, p.X_train[model.columns_].mean().to_numpy())


def test_annual_refit_never_uses_unreleased_labels():
    df = frame(); p = shared_split(df, 26)
    out = refit_annually(FINAL_CONFIG, df, p.y_test.index, period=10)
    assert out.index.equals(p.y_test.index)
    for start in range(0, len(out), 10):
        first = out.index[start]
        assert out['fit_last'].iloc[start] == first - pd.Timedelta(weeks=2)
    assert flatten_all(df).loc[p.X_test.index].equals(p.X_test)


def test_search_ranks_by_validation_only():
    p = shared_split(frame(), 26)
    idx = p.X_train.index
    folds = [{'fit_last': str(idx[120].date()), 'validation_first': str(idx[122].date()),
              'validation_last': str(idx[-1].date())}]
    assert all(m.sum() for pair in fold_masks(idx, folds) for m in pair)
    grid = [SVRConfig('current', 'residual', 'linear', 0.3, 1.0, 0.5), SVRConfig('current', 'level', 'rbf', 1, 1.0, 0.1)]
    trials = search(p.X_train, p.y_train, folds, grid, n_jobs=1)
    assert len(trials) == 2 and trials['RMSE'].is_monotonic_increasing


def test_default_grid_contains_final_config():
    grid = default_grid()
    assert len(grid) == len(set(grid)) == 2066
    assert FINAL_CONFIG in grid
    assert ANCHOR_COLUMN.endswith('_history_0')
