"""Shared chronological experimental protocol; run LSTM with weekly demand data."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import json
import numpy as np
import pandas as pd

from .data import TARGET, FEATURES, load_processed, ROOT
from .models.lstm import LSTMConfig, fit_lstm, save_results, regression_metrics

LOOKBACK = 26
EMBARGO = 1

@dataclass
class SharedSplit:
    split: int
    validation_start: int
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    X_fit: pd.DataFrame
    X_val: pd.DataFrame
    y_fit: pd.Series
    y_val: pd.Series


def shared_split(frame: pd.DataFrame, lookback: int = LOOKBACK) -> SharedSplit:
    """Flatten exactly the same feature history the LSTM sees for other models.

    Last pre-test and pre-validation labels are embargoed: at the first
    forecast origin, those labels have not been released yet.
    """
    if lookback < 1 or not frame.index.is_unique or not frame.index.is_monotonic_increasing:
        raise ValueError('Need positive lookback and sorted unique dates')
    split = int(len(frame) * .8)
    validation_start = int(split * .8)
    if not lookback < validation_start - EMBARGO < split - EMBARGO or len(frame) - split < 2:
        raise ValueError('Not enough data for the split and lookback')
    flat = pd.concat([frame[FEATURES].shift(lag).add_suffix(f'_history_{lag}')
                      for lag in range(lookback - 1, -1, -1)], axis=1).iloc[lookback-1:]
    y = frame[TARGET]
    if not np.isfinite(flat.to_numpy()).all() or not np.isfinite(y.to_numpy()).all():
        raise ValueError('Nonfinite inputs')
    def partition(start, end):
        idx = frame.index[max(start, lookback-1):end]
        return flat.loc[idx], y.loc[idx]
    x_train, y_train = partition(0, split-EMBARGO)
    x_test, y_test = partition(split, len(frame))
    x_fit, y_fit = partition(0, validation_start-EMBARGO)
    x_val, y_val = partition(validation_start, split-EMBARGO)
    return SharedSplit(split, validation_start, x_train, x_test, y_train, y_test, x_fit, x_val, y_fit, y_val)


def train_weekly(frame, config=None):
    config = config or LSTMConfig(lookback=LOOKBACK)
    if config.validation_fraction != .2:
        raise ValueError('Shared protocol requires validation_fraction=.2')
    split = shared_split(frame, config.lookback)
    result = fit_lstm(frame, TARGET, FEATURES, train_end=split.split, config=config, aligned=True, embargo=EMBARGO)
    if not result.predictions.index.equals(split.y_test.index):
        raise RuntimeError('LSTM and shared test dates differ')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csv', type=Path)
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'outputs' / 'lstm')
    parser.add_argument('--lookback', type=int, default=LOOKBACK)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--device', choices=['cpu','cuda'], default='cpu')
    parser.add_argument('--hidden-size', type=int, default=32)
    parser.add_argument('--layers', type=int, default=2)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    frame = load_processed(args.csv)
    result = train_weekly(frame, LSTMConfig(lookback=args.lookback, epochs=args.epochs, device=args.device,
                                          hidden_size=args.hidden_size, num_layers=args.layers, seed=args.seed))
    save_results(result, args.output_dir)
    print(result.metrics.to_string())
    print(json.dumps(result.metadata, indent=2))
    print(f'Outputs: {args.output_dir}')

if __name__ == '__main__':
    main()
