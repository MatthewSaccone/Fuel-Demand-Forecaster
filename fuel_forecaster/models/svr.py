"""Independent Support Vector Regression forecaster for weekly U.S. gasoline demand.

The SVR shares only the *task* with the other models: the frozen processed
dataset, the target, the 354 comparison weeks (2019-03-22 to 2025-12-26) and the
rule that a forecast made at the previous Friday can use demand released up to
two weeks before the target week. Everything else is its own:

* Features (``build_features``) designed for a kernel model: recent demand lags,
  smoothed levels, the same week last year, seasonal harmonics and specific
  holiday weeks, plus the market predictors already in the dataset.
* Target: demand minus an anchor (by default the latest 4-week mean), so an RBF
  kernel can follow levels outside the training range (e.g. April 2020).
* Protocol: rolling-origin (walk-forward) forecasting. Before each block of
  ``refit_every`` weeks the model is refitted on every label released by then.
* Selection: walk-forward validation on 2009-01-02 to 2019-03-08 only; test
  weeks never influence features, scaling, hyperparameters or the protocol.

It imports nothing from the LSTM code (no torch, no shared_split).

    python -m fuel_forecaster.models.svr final     # frozen config, seconds
    python -m fuel_forecaster.models.svr search    # full validation search (1,582 configs), ~1-2 h on 10 cores
    python -m fuel_forecaster.models.svr holdout   # 2026 weeks rebuilt from the raw files
"""
from __future__ import annotations

import argparse
import itertools
import json
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from fuel_forecaster.data import ROOT, TARGET, build_dataset, load_processed, read_raw

CONFIG_PATH = ROOT / 'configs' / 'svr_final.json'
VALIDATION_FIRST = '2009-01-02'
RELEASE_LAG = 2          # demand for week t-2 is the latest released at the forecast origin
HOLIDAYS = {'Thanksgiving Day': 'thanksgiving', 'Christmas Day': 'christmas', "New Year's Day": 'new_year',
            'Independence Day': 'july4', 'Memorial Day': 'memorial', 'Labor Day': 'labor'}


def regression_metrics(actual, predicted) -> dict:
    """MAE, RMSE, R2 and MAPE (%), the same definitions the notebook uses for every model."""
    actual, predicted = np.asarray(actual, float), np.asarray(predicted, float)
    return {'MAE': float(mean_absolute_error(actual, predicted)),
            'RMSE': float(np.sqrt(mean_squared_error(actual, predicted))),
            'R2': float(r2_score(actual, predicted)),
            'MAPE': float(np.mean(np.abs((actual - predicted) / actual)) * 100)}


def test_dates(frame: pd.DataFrame) -> pd.DatetimeIndex:
    """The group's comparison weeks: the last 20% of the processed rows."""
    return frame.index[int(len(frame) * .8):]


def validation_window(frame: pd.DataFrame) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Pre-test weeks used for selection; ends before the first test label is embargoed."""
    first_test = frame.index.get_loc(test_dates(frame)[0])
    return pd.Timestamp(VALIDATION_FIRST), frame.index[first_test - RELEASE_LAG]


# --------------------------------------------------------------------------
# Features: everything is known at the forecast origin (previous Friday)
# --------------------------------------------------------------------------
def holiday_flags(index: pd.DatetimeIndex) -> pd.DataFrame:
    """1 if the Saturday-Friday week ending on each date contains the holiday (observed date)."""
    hol = USFederalHolidayCalendar().holidays(index.min() - pd.Timedelta(days=7), index.max(), return_name=True)
    out = pd.DataFrame(0.0, index=index, columns=list(HOLIDAYS.values()))
    week_end = hol.index.to_period('W-FRI').end_time.normalize()
    for friday, name in zip(week_end, hol.to_numpy()):
        if name in HOLIDAYS and friday in out.index:
            out.loc[friday, HOLIDAYS[name]] = 1.0
    return out


def build_features(frame: pd.DataFrame) -> pd.DataFrame:
    """SVR inputs for every row of the processed dataset whose history is complete.

    Demand terms use only ``frame[TARGET].shift(k)`` with k >= RELEASE_LAG.
    Market terms reuse the dataset's ``*_lag_2`` columns, already aligned to
    the release delay. Calendar terms describe the target week, which is known.
    """
    d = frame[TARGET].astype(float)
    released = d.shift(RELEASE_LAG)
    f = pd.DataFrame(index=frame.index)
    for k in range(RELEASE_LAG, 9):                              # recent: weeks t-2 .. t-8
        f[f'demand_lag_{k}'] = d.shift(k)
    for w in (4, 13, 52):                                         # smooth levels
        f[f'demand_mean_{w}'] = released.rolling(w).mean()
    f['demand_ewm_2'] = released.ewm(halflife=2).mean()
    f['demand_ewm_8'] = released.ewm(halflife=8).mean()
    for k in (51, 52, 53):                                        # same week last year
        f[f'demand_lag_{k}'] = d.shift(k)
    f['demand_yoy_4'] = f['demand_mean_4'] - d.shift(52 + RELEASE_LAG).rolling(4).mean()
    f['last_year_step'] = d.shift(52) - d.shift(52 + RELEASE_LAG)  # last year's move into this week
    angle = 2 * np.pi * (frame.index.day_of_year.to_numpy() - 1) / 365.2425
    for h in (1, 2, 3):                                           # seasonal harmonics
        f[f'season_sin_{h}'], f[f'season_cos_{h}'] = np.sin(h * angle), np.cos(h * angle)
    target_week = holiday_flags(frame.index)
    f[target_week.columns] = target_week
    f['federal_holiday_count'] = frame['federal_holiday_count'].astype(float)
    for lag in (RELEASE_LAG, 52):                                 # holidays that distorted the lagged weeks
        shifted = holiday_flags(frame.index - pd.Timedelta(weeks=lag))
        f[[f'{c}_lag_{lag}' for c in shifted]] = shifted.to_numpy()
    gp, cp, inv = frame['gasoline_price_lag_2'], frame['crude_oil_price_lag_2'], frame['gasoline_inventory_lag_2']
    f['gasoline_price'] = gp
    f['gasoline_price_change_4'] = np.log(gp / gp.shift(4))
    f['crude_price_change_4'] = np.log(cp / cp.shift(4))
    f['inventory'] = inv
    f['inventory_change_4'] = inv - inv.shift(4)
    f['inventory_yoy'] = inv - inv.shift(52)
    f = f.dropna()
    if not np.isfinite(f.to_numpy()).all():
        raise ValueError('Nonfinite SVR features')
    return f


FEATURE_GROUPS = {
    'recent': tuple(f'demand_lag_{k}' for k in range(RELEASE_LAG, 9)),
    'smooth': ('demand_mean_4', 'demand_mean_13', 'demand_mean_52', 'demand_ewm_2', 'demand_ewm_8'),
    'annual': ('demand_lag_51', 'demand_lag_52', 'demand_lag_53', 'demand_yoy_4', 'last_year_step'),
    'calendar': tuple(f'season_{t}_{h}' for h in (1, 2, 3) for t in ('sin', 'cos')),
    'holidays': (*HOLIDAYS.values(), 'federal_holiday_count'),
    'holiday_lags': tuple(f'{h}_lag_{lag}' for lag in (RELEASE_LAG, 52) for h in HOLIDAYS.values()),
    'market': ('gasoline_price', 'gasoline_price_change_4', 'crude_price_change_4',
               'inventory', 'inventory_change_4', 'inventory_yoy'),
}
# Nested candidate sets: 'through_X' uses every group up to and including X, in the order above.
_ORDER = list(FEATURE_GROUPS)
FEATURE_SETS = {f'through_{g}': tuple(_ORDER[:i + 1]) for i, g in enumerate(_ORDER) if i >= 1}
ANCHORS = ('last', 'mean4', 'seasonal')


def anchor_values(features: pd.DataFrame, anchor: str) -> np.ndarray:
    """The level the SVR predicts a deviation from."""
    if anchor == 'last':
        return features[f'demand_lag_{RELEASE_LAG}'].to_numpy(float)
    if anchor == 'mean4':
        return features['demand_mean_4'].to_numpy(float)
    if anchor == 'seasonal':          # recent level plus last year's move into this week
        return (features['demand_mean_4'] + features['last_year_step']).to_numpy(float)
    raise ValueError(f'Unknown anchor {anchor!r}; choose from {ANCHORS}')


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class SVRConfig:
    feature_set: str = 'through_market'
    anchor: str = 'mean4'
    kernel: str = 'rbf'
    C: float = 30.0
    gamma_scale: float = 0.03       # gamma = gamma_scale / n_features (inputs are standardized)
    epsilon: float = 0.5            # in standardized residual units
    refit_every: int = 1            # weeks between refits during walk-forward forecasting
    window: int | None = None       # training rows; None = all released history

    @property
    def columns(self) -> list[str]:
        if self.feature_set not in FEATURE_SETS:
            raise ValueError(f'Unknown feature set {self.feature_set!r}; choose from {list(FEATURE_SETS)}')
        return [c for g in FEATURE_SETS[self.feature_set] for c in FEATURE_GROUPS[g]]


class SVRForecaster:
    """Standardize inputs and residual target on the fitting rows, then epsilon-SVR."""

    def __init__(self, config: SVRConfig):
        self.config = config

    def fit(self, features: pd.DataFrame, y) -> 'SVRForecaster':
        c = self.config
        x = features[c.columns].to_numpy(float)
        r = (np.asarray(y, float) - anchor_values(features, c.anchor))[:, None]
        self.x_scaler_, self.y_scaler_ = StandardScaler().fit(x), StandardScaler().fit(r)
        gamma = c.gamma_scale / x.shape[1] if c.kernel == 'rbf' else 'scale'
        self.svr_ = SVR(kernel=c.kernel, C=c.C, gamma=gamma, epsilon=c.epsilon, cache_size=500)
        self.svr_.fit(self.x_scaler_.transform(x), self.y_scaler_.transform(r).ravel())
        return self

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        x = self.x_scaler_.transform(features[self.config.columns].to_numpy(float))
        r = self.y_scaler_.inverse_transform(self.svr_.predict(x)[:, None]).ravel()
        return r + anchor_values(features, self.config.anchor)

    @property
    def n_support_(self) -> int:
        return int(self.svr_.support_.size)


def walk_forward(config: SVRConfig, features: pd.DataFrame, y: pd.Series, dates) -> pd.DataFrame:
    """Rolling-origin forecasts for ``dates``.

    For a block starting at target row p, the model is fitted on rows before
    p - 1, i.e. on labels up to target - 2 weeks, all released by the forecast
    origin (target - 1 week). It then forecasts the next ``refit_every`` weeks.
    """
    dates = pd.DatetimeIndex(dates)
    pos = features.index.get_indexer(dates)
    if (pos < 0).any():
        raise ValueError('Forecast dates lack complete SVR features')
    if not features.index.equals(y.index):
        y = y.loc[features.index]
    out, model = [], None
    for j, p in enumerate(pos):
        new_block = model is None or j % config.refit_every == 0
        if new_block:
            end = p - (RELEASE_LAG - 1)
            start = 0 if config.window is None else max(0, end - config.window)
            if end - start < 52:
                raise ValueError(f'Too little history to forecast {dates[j].date()}')
            model = SVRForecaster(config).fit(features.iloc[start:end], y.iloc[start:end])
            fit_last = features.index[end - 1]
        out.append((model.predict(features.iloc[p:p + 1])[0], fit_last))
    return pd.DataFrame(out, index=dates, columns=['svr', 'fit_last'])


# --------------------------------------------------------------------------
# Validation-only selection
# --------------------------------------------------------------------------
def stage1_grid() -> list[SVRConfig]:
    """Feature set x anchor x kernel hyperparameters, at a quarterly refit for speed."""
    rbf = itertools.product(['rbf'], [3, 10, 30, 100], [0.01, 0.03, 0.1, 0.3], [0.1, 0.25, 0.5, 1.0])
    lin = itertools.product(['linear'], [0.01, 0.03, 0.1, 0.3, 1.0], [1.0], [0.1, 0.25, 0.5, 1.0])
    params = list(itertools.chain(rbf, lin))
    return [SVRConfig(fs, an, k, C, g, e, refit_every=13)
            for fs, an, (k, C, g, e) in itertools.product(FEATURE_SETS, ANCHORS, params)]


def stage2_grid(best: list[SVRConfig]) -> list[SVRConfig]:
    """Refit frequency and training window for the best stage-1 models."""
    return [replace(c, refit_every=r, window=w) for c in best for r in (1, 4, 13, 52) for w in (None, 520)]


def score(config, features, y, dates) -> dict:
    p = walk_forward(config, features, y, dates)
    return {**asdict(config), **regression_metrics(y.loc[dates], p['svr'])}


def search(features, y, dates, grid, n_jobs=-1) -> pd.DataFrame:
    """Score every config on the validation dates; rank by RMSE, then MAE."""
    from joblib import Parallel, delayed
    rows = Parallel(n_jobs=n_jobs)(delayed(score)(c, features, y, dates) for c in grid)
    return pd.DataFrame(rows).sort_values(['RMSE', 'MAE'], kind='stable').reset_index(drop=True)


def config_from_row(row) -> SVRConfig:
    vals = {k: row[k] for k in SVRConfig.__dataclass_fields__}
    vals = {k: (v.item() if hasattr(v, 'item') else v) for k, v in vals.items()}
    vals['window'] = None if vals['window'] is None or pd.isna(vals['window']) else int(vals['window'])
    vals['refit_every'] = int(vals['refit_every'])
    return SVRConfig(**vals)


def run_search(frame, n_jobs=-1, top=10, checkpoint: Path | None = None, grid=None):
    features, y = build_features(frame), frame[TARGET]
    first, last = validation_window(frame)
    dates = features.index[(features.index >= first) & (features.index <= last)]
    if dates[-1] >= test_dates(frame)[0]:
        raise RuntimeError('Validation overlaps the test weeks')
    s1 = search(features, y, dates, grid or stage1_grid(), n_jobs)
    if checkpoint is not None:
        s1.to_csv(checkpoint, index=False)
    best = [config_from_row(r) for _, r in s1.head(top).iterrows()]
    s2 = search(features, y, dates, stage2_grid(best), n_jobs)
    trials = pd.concat([s1.assign(stage=1), s2.assign(stage=2)], ignore_index=True)
    trials['window'] = pd.to_numeric(trials['window'])                  # None -> NaN (expanding window)
    trials = (trials.drop_duplicates(subset=list(SVRConfig.__dataclass_fields__))
              .sort_values(['RMSE', 'MAE'], kind='stable').reset_index(drop=True))
    return config_from_row(trials.iloc[0]), trials, dates


def load_config(path: Path = CONFIG_PATH) -> SVRConfig:
    record = json.loads(Path(path).read_text(encoding='utf-8'))
    return SVRConfig(**record['config'])


# --------------------------------------------------------------------------
# Evaluation helpers
# --------------------------------------------------------------------------
def diebold_mariano(actual, a, b, loss='squared') -> dict:
    """DM test (h = 1, Harvey small-sample correction) of forecasts a vs b. Negative stat: a is better."""
    from scipy import stats
    ea, eb = np.asarray(actual, float) - np.asarray(a, float), np.asarray(actual, float) - np.asarray(b, float)
    diff = (ea ** 2 - eb ** 2) if loss == 'squared' else (np.abs(ea) - np.abs(eb))
    n = len(diff)
    stat = diff.mean() / np.sqrt(diff.var(ddof=1) / n) * np.sqrt((n - 1) / n)
    return {'statistic': float(stat), 'p_value': float(2 * stats.t.sf(abs(stat), df=n - 1))}


def forecast(frame: pd.DataFrame, config: SVRConfig, dates=None) -> pd.DataFrame:
    """Forecasts for ``dates`` under the selected refit schedule and under a single fit
    (trained once on labels released before the first date), plus the two baselines."""
    dates = test_dates(frame) if dates is None else pd.DatetimeIndex(dates)
    features, y = build_features(frame), frame[TARGET]
    rolling = walk_forward(config, features, y, dates)
    single = walk_forward(replace(config, refit_every=len(dates)), features, y, dates)
    return pd.DataFrame({'actual': y.loc[dates], 'svr': rolling['svr'], 'svr_single_fit': single['svr'],
                         'persistence': y.shift(RELEASE_LAG).loc[dates],
                         'seasonal_naive': y.shift(52).loc[dates],
                         'fit_last': rolling['fit_last'], 'single_fit_last': single['fit_last']}, index=dates)


# Report labels. The frozen config refits every 4 weeks; the single fit is trained once
# before the first forecast date, like the other group models in the main comparison.
REFIT = 'SVR (refit every 4 weeks)'
SINGLE = 'SVR (single fit)'
MODELS = {REFIT: 'svr', SINGLE: 'svr_single_fit',
          'Persistence': 'persistence', 'Seasonal naive': 'seasonal_naive'}


def summarize(pred: pd.DataFrame):
    metrics = pd.DataFrame({m: regression_metrics(pred.actual, pred[c]) for m, c in MODELS.items()}).T
    yearly = pd.concat([pd.DataFrame({m: regression_metrics(g.actual, g[c]) for m, c in MODELS.items()}).T
                        .assign(year=yr, weeks=len(g)) for yr, g in pred.groupby(pred.index.year)])
    return metrics, yearly


def save_plots(pred: pd.DataFrame, yearly: pd.DataFrame, out: Path, title: str):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.plot(pred.index, pred.actual, color='black', lw=1.2, label='Actual')
    ax.plot(pred.index, pred.svr, color='0.35', ls='--', lw=1.2, label=REFIT)
    ax.plot(pred.index, pred.persistence, color='0.65', ls=':', lw=1.2, label='Persistence')
    ax.set(ylabel='Thousand barrels/day', xlabel='Target week', title=title)
    ax.legend(frameon=False, ncol=3)
    ax.grid(axis='y', alpha=.2)
    fig.tight_layout()
    fig.savefig(out / 'forecasts.png', dpi=220)
    plt.close(fig)

    if yearly.year.nunique() > 1:
        styles = {REFIT: ('0.1', '-'), SINGLE: ('0.45', '-.'),
                  'Persistence': ('0.6', ':'), 'Seasonal naive': ('0.75', '--')}
        fig, ax = plt.subplots(figsize=(9, 4))
        piv = yearly.reset_index(names='model').pivot(index='year', columns='model', values='RMSE')
        for m, (col, ls) in styles.items():
            ax.plot(piv.index, piv[m], color=col, ls=ls, marker='o', label=m)
        ax.set(xlabel='Year', ylabel='RMSE (thousand barrels/day)', title='Yearly forecast error')
        ax.legend(frameon=False, fontsize=8)
        ax.grid(axis='y', alpha=.2)
        fig.tight_layout()
        fig.savefig(out / 'yearly_rmse.png', dpi=220)
        plt.close(fig)


def extended_frame(frame: pd.DataFrame, end: str, raw_dir: Path | None = None) -> pd.DataFrame:
    """Processed data extended past the frozen CSV from the archived raw files (for the holdout)."""
    extended, _ = build_dataset(read_raw(raw_dir or ROOT / 'dataset' / 'raw'), end=end)
    if (not extended.index[:len(frame)].equals(frame.index)
            or not np.allclose(extended.iloc[:len(frame)], frame, rtol=1e-10, atol=1e-9)):
        raise ValueError('Raw files no longer reproduce the frozen processed dataset')
    return extended


# --------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('mode', choices=['final', 'search', 'holdout'], nargs='?', default='final')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'outputs' / 'svr')
    parser.add_argument('--holdout-end', default='2026-11-27')
    parser.add_argument('--n-jobs', type=int, default=-1)
    args = parser.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    frame = load_processed()
    start = time.time()

    if args.mode == 'search':
        config, trials, dates = run_search(frame, args.n_jobs, checkpoint=out / 'stage1_trials.csv')
        trials.to_csv(out / 'trials.csv', index=False)
        best = trials.iloc[0]
        persistence = regression_metrics(frame[TARGET].loc[dates], frame[TARGET].shift(RELEASE_LAG).loc[dates])
        record = {'version': 2, 'model': 'SVR', 'config': asdict(config),
                  'validation': {'first': str(dates[0].date()), 'last': str(dates[-1].date()), 'weeks': len(dates),
                                 **{k: float(best[k]) for k in ('MAE', 'RMSE', 'R2', 'MAPE')}},
                  'validation_persistence': persistence, 'configs_searched': len(trials),
                  'selection': 'Walk-forward validation RMSE then MAE; stage 1 at a 13-week refit, '
                               'stage 2 refit frequency and window for the top 10. No test weeks used.',
                  'seconds': round(time.time() - start, 1)}
        (out / 'best_config.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
        print(trials.head(15).to_string())
        print(json.dumps(record, indent=2))
        return

    config = load_config()
    if args.mode == 'holdout':
        extended = extended_frame(frame, args.holdout_end)
        dates = extended.index[len(frame):]
        pred = forecast(extended, config, dates)
        title = f'{dates[0].date()} to {dates[-1].date()} holdout'
    else:
        pred = forecast(frame, config)
        title = '2019-2025 exploratory historical evaluation'
    metrics, yearly = summarize(pred)
    pred.to_csv(out / 'predictions.csv', index_label='date')
    metrics.to_csv(out / 'metrics.csv', index_label='model')
    yearly.to_csv(out / 'yearly_metrics.csv', index_label='model')
    save_plots(pred, yearly, out, title)
    dm = {f'SVR vs {m} ({loss})': diebold_mariano(pred.actual, pred.svr, pred[c], loss)
          for m, c in list(MODELS.items())[1:] for loss in ('squared', 'absolute')}
    no_2020 = pred[pred.index.year != 2020]
    meta = {'evaluation': title, 'config': asdict(config), 'first': str(pred.index[0].date()),
            'last': str(pred.index[-1].date()), 'weeks': len(pred), 'refits': int(pred.fit_last.nunique()),
            'metrics': metrics.to_dict('index'),
            'rmse_excluding_2020': {m: regression_metrics(no_2020.actual, no_2020[c])['RMSE'] for m, c in MODELS.items()}
            if len(no_2020) < len(pred) else None,
            'diebold_mariano': dm, 'seconds': round(time.time() - start, 1),
            'protocol': 'walk-forward; refit every config.refit_every weeks on labels released by the forecast origin '
                        '(target - 2 weeks); features use demand lagged >= 2 weeks',
            'limitations': 'Test weeks were inspected during earlier LSTM and SVR work, so 2019-2025 is exploratory. '
                           'EIA data are revised vintages with approximated publication delays.'}
    (out / 'run_metadata.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    print(metrics.round(3).to_string())
    print(json.dumps({k: meta[k] for k in ('rmse_excluding_2020', 'diebold_mariano', 'seconds')}, indent=2))


if __name__ == '__main__':
    main()
