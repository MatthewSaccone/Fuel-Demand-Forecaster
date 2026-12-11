"""Reproduce the frozen LSTM experiments, without running another search."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from . import adaptive
from .data import ROOT, TARGET, FEATURES, build_dataset, read_raw, load_processed
from .experiment import EMBARGO, shared_split
from .models.lstm import regression_metrics
from .tuning import fingerprint

CONFIG = ROOT / 'configs' / 'lstm_final.json'
HISTORICAL = '2019–2025 exploratory historical evaluation'
HOLDOUT = '2026 holdout reproduction (previously evaluated)'
FIXED = 'LSTM (fixed tuned)'
ADAPTIVE = 'LSTM (annual retraining)'
COLUMNS = {FIXED: 'fixed_lstm', ADAPTIVE: 'adaptive_lstm',
           'Persistence': 'persistence', 'Seasonal naive': 'seasonal_naive'}


def load_config(path=CONFIG):
    record = json.loads(Path(path).read_text(encoding='utf-8'))
    if (record['version'] != 1 or record['trial'] != asdict(adaptive.TRIAL)
            or record['epochs'] != adaptive.EPOCHS or record['period'] != 52
            or record['features'] != FEATURES or record['seed'] != 42
            or record['weight'] != 1.0 or record['guard'] is not False
            or record['embargo'] != EMBARGO):
        raise ValueError('Frozen configuration does not match implementation; do not silently retune it')
    return record


def verify_base(frame, record):
    # Hashes are taken after rounding to 8 decimals: CSV float parsing differs in the last
    # bit across platforms and pandas versions, so exact hashes (base_hash, pretest_hash,
    # recorded on Linux with pandas 2.2.3) are kept only as provenance.
    split = int(len(frame) * .8)
    if (len(frame) != record['base_rows'] or str(frame.index[-1].date()) != record['base_end']
            or str(frame.index[0].date()) != record['base_start']
            or fingerprint(frame.iloc[:split-EMBARGO].round(8)) != record['pretest_hash_rounded8']
            or fingerprint(frame.round(8)) != record['base_hash_rounded8']):
        raise ValueError('Dataset differs from frozen experiment. Restore the original processed CSV; do not refresh data for reproduction.')
    return split


def score(predictions):
    return pd.DataFrame({name: regression_metrics(predictions.actual, predictions[col])
                         for name, col in COLUMNS.items() if col in predictions}).T


def historical_predictions(frame, record, device='cpu', threads=1):
    start = verify_base(frame, record)
    fixed = adaptive.rolling_predict(frame, start, len(frame), 0, device, threads, record['epochs'])
    annual = adaptive.rolling_predict(frame, start, len(frame), record['period'], device, threads, record['epochs'])
    expected = shared_split(frame, record['trial']['lookback']).y_test.index
    if not fixed.index.equals(expected) or not annual.index.equals(expected):
        raise RuntimeError('Forecast dates do not match the shared comparison dates')
    return pd.DataFrame({'actual': frame.loc[expected, TARGET], 'fixed_lstm': fixed.lstm,
                         'adaptive_lstm': annual.lstm, 'persistence': annual.persistence,
                         'seasonal_naive': annual.seasonal_naive,
                         'fixed_fit_last': fixed.fit_last, 'adaptive_fit_last': annual.fit_last}, index=expected)


def holdout_predictions(frame, record, raw_dir=None, device='cpu', threads=1):
    verify_base(frame, record)
    raw_dir = raw_dir or ROOT / 'dataset' / 'raw'
    extended, _ = build_dataset(read_raw(raw_dir), end=record['holdout_end'])
    if (len(extended) != len(frame) + record['holdout_rows']
            or not extended.index[:len(frame)].equals(frame.index)
            or not np.allclose(extended.iloc[:len(frame)], frame, rtol=1e-10, atol=1e-9)
            or fingerprint(extended.round(8)) != record['extended_hash_rounded8']):
        raise ValueError('Raw data no longer reproduce the frozen base and holdout. Restore the archived raw CSVs.')
    p = adaptive.rolling_predict(extended, len(frame), len(extended), record['period'], device, threads, record['epochs'])
    if not p.index.equals(extended.index[len(frame):]):
        raise RuntimeError('Holdout date mismatch')
    # The 48-week holdout is shorter than the 52-week refit interval.
    # Only one fit takes place; a duplicate fixed-fit score would be redundant.
    return pd.DataFrame({'actual': extended.loc[p.index, TARGET], 'adaptive_lstm': p.lstm,
                         'persistence': p.persistence, 'seasonal_naive': p.seasonal_naive,
                         'adaptive_fit_last': p.fit_last}, index=p.index)


def save_report(predictions, out, record, period, device='cpu', threads=1):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    metrics = score(predictions)
    predictions.to_csv(out/'predictions.csv', index_label='date')
    metrics.to_csv(out/'metrics.csv', index_label='model')
    yearly = pd.concat([score(g).assign(year=year, weeks=len(g))
                        for year, g in predictions.groupby(predictions.index.year)])
    yearly.to_csv(out/'yearly_metrics.csv', index_label='model')
    # Black/gray, print-friendly plots, with distinct line styles.
    styles = {'actual': ('black', '-'), 'adaptive_lstm': ('0.25', '--'),
              'fixed_lstm': ('0.55', '-.'), 'persistence': ('0.6', ':'),
              'seasonal_naive': ('0.75', '--')}
    fig, ax = plt.subplots(figsize=(11, 4.2))
    for col in ('actual', 'adaptive_lstm', 'fixed_lstm', 'persistence'):
        if col in predictions:
            color, ls = styles[col]
            label = 'Actual' if col == 'actual' else next(k for k,v in COLUMNS.items() if v == col)
            ax.plot(predictions.index, predictions[col], color=color, linestyle=ls, label=label, linewidth=1.2)
    ax.set(ylabel='Thousand barrels/day', xlabel='Target week', title=period)
    ax.legend(frameon=False, ncol=2); ax.grid(axis='y', alpha=.2)
    fig.tight_layout(); fig.savefig(out/'forecasts.png', dpi=220); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4))
    order = [name for name in COLUMNS if name in metrics.index]
    vals = metrics.loc[order,'RMSE']
    ax.barh(order[::-1], vals.iloc[::-1], color='0.4'); ax.set_xlabel('RMSE (thousand barrels/day)')
    ax.set_title(period); ax.grid(axis='x', alpha=.2)
    fig.tight_layout(); fig.savefig(out/'rmse.png', dpi=220); plt.close(fig)
    if len(yearly.year.unique()) > 1:
        fig, ax = plt.subplots(figsize=(9, 4))
        pivot = yearly.reset_index(names='model').pivot(index='year', columns='model', values='RMSE')
        for name,col in COLUMNS.items():
            if name in pivot:
                color,ls = styles[col]; ax.plot(pivot.index, pivot[name], label=name, color=color, ls=ls, marker='o')
        ax.set(xlabel='Year', ylabel='RMSE (thousand barrels/day)', title='Yearly forecast error')
        ax.legend(frameon=False, fontsize=8); ax.grid(axis='y', alpha=.2)
        fig.tight_layout(); fig.savefig(out/'yearly_rmse.png', dpi=220); plt.close(fig)
    metadata = {'evaluation': period, 'first': str(predictions.index[0].date()), 'last': str(predictions.index[-1].date()),
                'weeks': len(predictions), 'configuration': record, 'torch_version': str(torch.__version__),
                'pandas_version': pd.__version__, 'device': device, 'threads': threads,
                'protocol': 'rolling one-week forecasts; annual model refits with released labels only; fixed model uses one fit',
                'predictions_sha256': hashlib.sha256((out/'predictions.csv').read_bytes()).hexdigest()}
    (out/'run_metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    return metrics


def run_historical(frame=None, out=None, device='cpu', threads=1):
    frame = load_processed() if frame is None else frame
    record = load_config()
    predictions = historical_predictions(frame, record, device, threads)
    metrics = save_report(predictions, out or ROOT/'outputs'/'final_lstm'/'historical', record, HISTORICAL, device, threads)
    return predictions, metrics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('period', choices=['historical','holdout'])
    p.add_argument('--device', choices=['cpu','cuda'], default='cpu')
    p.add_argument('--threads', type=int, default=1)
    p.add_argument('--output-dir', type=Path)
    a = p.parse_args()
    if a.period == 'historical':
        _, metrics = run_historical(out=a.output_dir, device=a.device, threads=a.threads)
    else:
        record = load_config(); frame = load_processed()
        predictions = holdout_predictions(frame, record, device=a.device, threads=a.threads)
        metrics = save_report(predictions, a.output_dir or ROOT/'outputs'/'final_lstm'/'holdout', record, HOLDOUT, a.device, a.threads)
    print(metrics.to_string())


if __name__ == '__main__':
    main()
