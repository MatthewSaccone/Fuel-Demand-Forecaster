import json
import subprocess
import sys
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from fuel_forecaster.data import ROOT, SERIES, TARGET, build_dataset
from fuel_forecaster.models import svr


def frame(periods=700):
    dates = pd.date_range('2005-01-07', periods=periods, freq='W-FRI')
    t = np.arange(len(dates), dtype=float)
    rng = np.random.default_rng(0)
    raw = {name: pd.Series(5000 + i * 100 + 2 * t + 300 * np.sin(2 * np.pi * t / 52.18) + rng.normal(0, 40, len(t)),
                           index=dates - pd.Timedelta(days=4 if weekday == 'Monday' else 0), name=name)
           for i, (name, (_, _, weekday)) in enumerate(SERIES.items())}
    df, _ = build_dataset(raw, str(dates[0].date()), str(dates[-1].date()))
    return df


FAST = svr.SVRConfig(feature_set='through_market', anchor='mean4', kernel='rbf', C=10, gamma_scale=0.1,
                     epsilon=0.5, refit_every=26)


def test_does_not_depend_on_the_lstm_pipeline():
    code = ('import sys, fuel_forecaster.models.svr; '
            'bad = [m for m in ("torch", "fuel_forecaster.experiment", "fuel_forecaster.tuning", '
            '"fuel_forecaster.models.lstm") if m in sys.modules]; assert not bad, bad')
    subprocess.run([sys.executable, '-c', code], check=True, cwd=ROOT)


def test_features_use_only_released_demand():
    df = frame()
    base = svr.build_features(df)
    k = 400
    changed = df.copy()
    changed.iloc[k, changed.columns.get_loc(TARGET)] += 5000
    diff = (svr.build_features(changed) != base).any(axis=1)
    first_changed = df.index.get_loc(diff[diff].index[0])
    assert first_changed == k + svr.RELEASE_LAG


def test_holiday_flags_mark_the_right_weeks():
    idx = pd.DatetimeIndex(['2024-11-29', '2024-12-06', '2024-12-27', '2024-07-05'])
    flags = svr.holiday_flags(idx)
    assert flags.loc['2024-11-29', 'thanksgiving'] == 1 and flags.loc['2024-12-06'].sum() == 0
    assert flags.loc['2024-12-27', 'christmas'] == 1 and flags.loc['2024-07-05', 'july4'] == 1


def test_feature_sets_are_nested_and_complete():
    sets = list(svr.FEATURE_SETS.values())
    assert all(set(a) < set(b) for a, b in zip(sets, sets[1:]))
    features = svr.build_features(frame())
    assert set(svr.SVRConfig(feature_set='through_market').columns) == set(features.columns)


def test_walk_forward_never_trains_on_unreleased_labels():
    df = frame(); features = svr.build_features(df)
    dates = features.index[-60:]
    for refit in (1, 7):
        out = svr.walk_forward(replace(FAST, refit_every=refit), features, df[TARGET], dates)
        assert out.index.equals(dates) and np.isfinite(out.svr).all()
        assert (out.fit_last <= out.index - pd.Timedelta(weeks=svr.RELEASE_LAG)).all()
        assert out.fit_last.nunique() == -(-len(dates) // refit)


def test_future_labels_do_not_change_forecasts():
    df = frame(); features = svr.build_features(df)
    dates = features.index[-30:]
    before = svr.walk_forward(FAST, features, df[TARGET], dates)
    later = df.copy()
    later.loc[later.index > dates[0] - pd.Timedelta(weeks=svr.RELEASE_LAG), TARGET] += 3000
    after = svr.walk_forward(FAST, svr.build_features(later), later[TARGET], dates[:1])
    assert after.svr.iloc[0] == pytest.approx(before.svr.iloc[0])


def test_residual_anchor_follows_levels_outside_training_range():
    df = frame(); features = svr.build_features(df)
    model = svr.SVRForecaster(FAST).fit(features.iloc[:-50], df[TARGET].loc[features.index[:-50]])
    shifted = features.iloc[-50:].copy()
    demand_cols = [c for c in shifted if c.startswith('demand_') and 'yoy' not in c]
    shifted[demand_cols] += 4000
    assert model.predict(shifted).min() > df[TARGET].max()


def test_search_ranks_by_validation_rmse():
    df = frame(); features = svr.build_features(df)
    dates = features.index[-80:-40]
    grid = [FAST, replace(FAST, feature_set='through_smooth', kernel='linear', C=0.1)]
    trials = svr.search(features, df[TARGET], dates, grid, n_jobs=1)
    assert len(trials) == 2 and trials.RMSE.is_monotonic_increasing
    assert svr.config_from_row(trials.iloc[0]) in grid


def test_validation_window_ends_before_test():
    df = frame()
    first, last = svr.validation_window(df)
    test = svr.test_dates(df)
    assert last == test[0] - pd.Timedelta(weeks=svr.RELEASE_LAG) and len(test) == len(df) - int(len(df) * .8)


def test_forecast_reports_baselines_on_requested_dates():
    df = frame(); dates = svr.test_dates(df)[:20]
    pred = svr.forecast(df, replace(FAST, refit_every=4), dates)
    assert pred.index.equals(dates)
    assert pred.persistence.equals(df[TARGET].shift(2).loc[dates])
    assert pred.single_fit_last.nunique() == 1
    metrics, yearly = svr.summarize(pred)
    assert list(metrics.index) == list(svr.MODELS)


def test_diebold_mariano_detects_a_better_forecast():
    rng = np.random.default_rng(1)
    actual = rng.normal(size=300)
    good, bad = actual + rng.normal(0, .1, 300), actual + rng.normal(0, 1, 300)
    res = svr.diebold_mariano(actual, good, bad)
    assert res['statistic'] < 0 and res['p_value'] < 1e-6


def test_frozen_config_loads():
    record = json.loads(svr.CONFIG_PATH.read_text())
    config = svr.load_config()
    assert record['version'] == 2 and config.feature_set in svr.FEATURE_SETS and config.anchor in svr.ANCHORS
    assert record['validation']['RMSE'] < record['validation_persistence']['RMSE']


def test_run_search_two_stages_without_duplicates():
    df = frame()
    grid = [replace(FAST, refit_every=13), replace(FAST, C=3, refit_every=13)]
    config, trials, dates = svr.run_search(df, n_jobs=1, top=1, grid=grid)
    fields = list(svr.SVRConfig.__dataclass_fields__)
    assert not trials.duplicated(subset=fields).any() and set(trials.stage) == {1, 2}
    assert len(trials) == 2 + 8 - 1          # stage 2 (winner x 4 refits x 2 windows) repeats one stage-1 config
    assert config == svr.config_from_row(trials.iloc[0]) and dates[-1] < svr.test_dates(df)[0]
