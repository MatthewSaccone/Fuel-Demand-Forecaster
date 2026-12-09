"""ARCHIVED (SVR v1). Superseded by fuel_forecaster/models/svr.py; kept for the record only.

This version depended on the LSTM pipeline (shared_split's 312 flattened
columns, the LSTM tuning folds and the adaptive LSTM's annual refit
schedule). It is not importable as part of the package. The command-line
runner is omitted; the model, grid and refit code are unchanged.

Support Vector Regression for the shared weekly gasoline-demand comparison.

Works on the same flattened 26-week x 12-feature inputs (312 columns) that
``shared_split`` gives every tabular model, and on the same 354 test dates.

Two choices matter most for SVR on this data:

* Feature subset. An RBF kernel measures distance across *all* columns, so
  312 highly correlated columns (week_sin repeated 26 times, overlapping
  rolling means) blur the distance. A compact subset of the same columns is
  usually better. Selecting columns uses no extra information.
* Residual target. An RBF SVR cannot predict outside the range of training
  targets. Test demand falls to 5,065 (Apr 2020) while training never goes
  below 6,321, so the model predicts demand minus the latest released demand
  (``gasoline_demand_lag_2`` at the forecast row) and adds that anchor back.

Selection mirrors the LSTM: the two expanding-window validation folds from
``fuel_forecaster.tuning.validation_folds`` (2008-05-23..2013-10-11 and
2013-10-18..2019-03-08), ranked by pooled validation RMSE, then MAE.
Test data never touch selection, scaling or fitting.
"""
from __future__ import annotations

import argparse
import itertools
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

ANCHOR_COLUMN = 'gasoline_demand_lag_2_history_0'


def regression_metrics(actual, predicted):
    """Same definitions as fuel_forecaster.models.lstm.regression_metrics."""
    actual, predicted = np.asarray(actual, float), np.asarray(predicted, float)
    return {'MAE': float(mean_absolute_error(actual, predicted)),
            'RMSE': float(np.sqrt(mean_squared_error(actual, predicted))),
            'R2': float(r2_score(actual, predicted)),
            'MAPE': float(np.mean(np.abs((actual - predicted) / actual)) * 100)}


# --------------------------------------------------------------------------
# Feature subsets of the shared 312 flattened columns
# --------------------------------------------------------------------------
def columns_for(feature_set: str, columns) -> list[str]:
    """Return the shared columns a feature set uses, in their original order.

    current      : the 12 features at the forecast row (history_0)
    current+demand8 : current + released demand for the 7 weeks before it
                   (gasoline_demand_lag_2_history_1..7 = demand lags 3..9)
    current+demand8+prices4 : the above + price/crude/inventory history_1..3
    all          : all 312 columns (the shared default)
    """
    columns = list(columns)
    current = [c for c in columns if c.endswith('_history_0')]
    demand = [f'gasoline_demand_lag_2_history_{k}' for k in range(1, 8)]
    prices = [f'{name}_lag_2_history_{k}' for k in range(1, 4)
              for name in ('gasoline_price', 'crude_oil_price', 'gasoline_inventory')]
    sets = {'current': current,
            'current+demand8': current + demand,
            'current+demand8+prices4': current + demand + prices,
            'all': columns}
    if feature_set not in sets:
        raise ValueError(f'Unknown feature set {feature_set!r}; choose from {sorted(sets)}')
    chosen = set(sets[feature_set])
    missing = chosen.difference(columns)
    if missing:
        raise ValueError(f'Shared inputs lack columns: {sorted(missing)[:5]}')
    return [c for c in columns if c in chosen]


# --------------------------------------------------------------------------
# Estimator
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class SVRConfig:
    feature_set: str = 'current+demand8'
    target: str = 'residual'          # 'residual' or 'level'
    kernel: str = 'rbf'               # 'rbf' or 'linear'
    C: float = 1.0
    gamma_scale: float = 1.0          # gamma = gamma_scale / n_features (inputs are standardized)
    epsilon: float = 0.1              # in standardized target units


class FuelSVR(BaseEstimator, RegressorMixin):
    """Column subset -> StandardScaler -> SVR, with a scaled (residual) target.

    Accepts the shared flattened DataFrame and returns predictions in
    thousand barrels/day. Scalers are fitted only on the rows passed to fit().
    """

    def __init__(self, feature_set='current+demand8', target='residual', kernel='rbf',
                 C=1.0, gamma_scale=1.0, epsilon=0.1):
        self.feature_set, self.target, self.kernel = feature_set, target, kernel
        self.C, self.gamma_scale, self.epsilon = C, gamma_scale, epsilon

    def _anchor(self, X):
        if self.target == 'level':
            return np.zeros(len(X))
        if self.target != 'residual':
            raise ValueError("target must be 'residual' or 'level'")
        return X[ANCHOR_COLUMN].to_numpy(float)

    def fit(self, X: pd.DataFrame, y):
        self.columns_ = columns_for(self.feature_set, X.columns)
        gamma = self.gamma_scale / len(self.columns_) if self.kernel == 'rbf' else 'scale'
        svr = SVR(kernel=self.kernel, C=self.C, gamma=gamma, epsilon=self.epsilon, cache_size=500)
        pipe = Pipeline([('scale', StandardScaler()), ('svr', svr)])
        self.model_ = TransformedTargetRegressor(regressor=pipe, transformer=StandardScaler())
        self.model_.fit(X[self.columns_].to_numpy(float), np.asarray(y, float) - self._anchor(X))
        return self

    def predict(self, X: pd.DataFrame):
        return self.model_.predict(X[self.columns_].to_numpy(float)) + self._anchor(X)

    @property
    def n_support_(self):
        return int(self.model_.regressor_.named_steps['svr'].support_.size)


def make_svr(config: SVRConfig) -> FuelSVR:
    return FuelSVR(**asdict(config))


# --------------------------------------------------------------------------
# Validation-only selection (same folds and ranking as the LSTM)
# --------------------------------------------------------------------------
def fold_masks(index: pd.DatetimeIndex, folds: list[dict]):
    """Boolean (fit, validation) masks on X_train's dates for each fold."""
    out = []
    for f in folds:
        fit = index <= pd.Timestamp(f['fit_last'])
        val = (index >= pd.Timestamp(f['validation_first'])) & (index <= pd.Timestamp(f['validation_last']))
        if not fit.any() or not val.any():
            raise ValueError(f'Empty fold {f}')
        out.append((fit, val))
    return out


def lstm_validation_folds(frame: pd.DataFrame, split: int, embargo: int = 1, count: int = 2, lookback: int = 26):
    """The LSTM's two validation folds, expressed as dates."""
    from fuel_forecaster.tuning import validation_folds
    pretest = frame.iloc[:split - embargo]
    return [{'fit_last': str(pretest.index[a - 1].date()), 'validation_first': str(pretest.index[b].date()),
             'validation_last': str(pretest.index[c - 1].date())}
            for a, b, c in validation_folds(len(pretest), count, lookback)]


def default_grid():
    """The full grid searched for the final model (2,066 unique configurations).

    Stage 1 is a coarse grid over every feature set, target and kernel. Stages
    2-3 extend gamma, C and epsilon where stage-1 winners sat on the grid edge.
    All stages use validation folds only.
    """
    sets = ('current', 'current+demand8', 'current+demand8+prices4', 'all')
    both = ('residual', 'level')
    P = itertools.product
    stage1 = itertools.chain(
        P(sets, both, ['rbf'], [0.3, 1, 3, 10, 30, 100], [0.03, 0.1, 0.3, 1.0], [0.0, 0.05, 0.1, 0.25, 0.5]),
        P(sets, both, ['linear'], [0.003, 0.01, 0.03, 0.1, 0.3, 1], [1.0], [0.0, 0.05, 0.1, 0.25, 0.5]))
    stage2 = itertools.chain(
        P(['current', 'current+demand8+prices4', 'all'], both, ['rbf'], [10, 30, 100, 300, 1000, 3000],
          [0.003, 0.01, 0.03, 0.1], [0.1, 0.25, 0.5, 0.75, 1.0]),
        P(['current'], both, ['linear'], [0.01, 0.03, 0.1, 0.3, 1, 3], [1.0], [0.25, 0.5, 0.75, 1.0]))
    eps = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0]
    stage3 = itertools.chain(
        P(['current', 'current+demand8+prices4'], both, ['rbf'], [30, 100, 300, 1000], [0.003, 0.01, 0.03], eps),
        P(['current', 'current+demand8+prices4'], both, ['linear'], [0.03, 0.1, 0.3, 1, 3], [1.0], eps))
    unique = dict.fromkeys(SVRConfig(*row) for row in itertools.chain(stage1, stage2, stage3))
    return list(unique)


# Selected by the search above (pooled validation RMSE 245.40 vs persistence 322.62).
FINAL_CONFIG = SVRConfig(feature_set='current', target='residual', kernel='linear',
                         C=0.3, gamma_scale=1.0, epsilon=1.5)


def fit_predict_final(X_train, y_train, X_test, config: SVRConfig = FINAL_CONFIG) -> pd.Series:
    """One fixed fit on the full pre-test set; predictions on the shared test dates."""
    model = make_svr(config).fit(X_train, y_train)
    return pd.Series(model.predict(X_test), index=X_test.index, name='svr')


def _score_config(config, X, y, masks):
    preds, actual = [], []
    for fit, val in masks:
        model = make_svr(config).fit(X.loc[fit], y.loc[fit])
        preds.append(model.predict(X.loc[val]))
        actual.append(y.loc[val].to_numpy(float))
    return {**asdict(config), **regression_metrics(np.concatenate(actual), np.concatenate(preds))}


def search(X_train, y_train, folds, grid=None, n_jobs=-1) -> pd.DataFrame:
    """Score every config on the validation folds; rank by RMSE then MAE."""
    from joblib import Parallel, delayed
    grid = grid or default_grid()
    masks = fold_masks(X_train.index, folds)
    rows = Parallel(n_jobs=n_jobs)(delayed(_score_config)(c, X_train, y_train, masks) for c in grid)
    return pd.DataFrame(rows).sort_values(['RMSE', 'MAE']).reset_index(drop=True)


def best_config(trials: pd.DataFrame, **filters) -> SVRConfig:
    rows = trials
    for key, value in filters.items():
        rows = rows[rows[key] == value]
    best = rows.iloc[0]
    return SVRConfig(**{k: (best[k].item() if hasattr(best[k], 'item') else best[k])
                        for k in SVRConfig.__dataclass_fields__})


def validation_persistence(X_train, y_train, folds):
    masks = fold_masks(X_train.index, folds)
    actual = np.concatenate([y_train.loc[v].to_numpy(float) for _, v in masks])
    anchor = np.concatenate([X_train.loc[v, ANCHOR_COLUMN].to_numpy(float) for _, v in masks])
    return regression_metrics(actual, anchor)


# --------------------------------------------------------------------------
# Secondary track: annual refit, same schedule as the adaptive LSTM
# --------------------------------------------------------------------------
def flatten_all(frame: pd.DataFrame, lookback: int = 26) -> pd.DataFrame:
    """Every row's flattened inputs, built exactly as in experiment.shared_split."""
    from fuel_forecaster.data import FEATURES
    return pd.concat([frame[FEATURES].shift(lag).add_suffix(f'_history_{lag}')
                      for lag in range(lookback - 1, -1, -1)], axis=1).iloc[lookback - 1:]


def refit_annually(config: SVRConfig, frame: pd.DataFrame, test_index: pd.DatetimeIndex,
                   period: int = 52, embargo: int = 1, lookback: int = 26) -> pd.DataFrame:
    """Refit every `period` test weeks on all labels released before the block.

    For a block starting at target row s, the fit uses targets strictly before
    row s - embargo, matching the adaptive LSTM (fit_last = first target - 2 weeks).
    """
    from fuel_forecaster.data import TARGET
    flat, y = flatten_all(frame, lookback), frame[TARGET]
    positions = frame.index.get_indexer(test_index)
    if (positions < 0).any():
        raise ValueError('Test dates missing from frame')
    out = []
    for b in range(0, len(test_index), period):
        block = test_index[b:b + period]
        fit_end = frame.index[positions[b] - embargo]          # exclusive
        fit_idx = flat.index[flat.index < fit_end]
        model = make_svr(config).fit(flat.loc[fit_idx], y.loc[fit_idx])
        out.append(pd.DataFrame({'svr_annual': model.predict(flat.loc[block]),
                                 'fit_last': fit_idx[-1]}, index=block))
    return pd.concat(out)
